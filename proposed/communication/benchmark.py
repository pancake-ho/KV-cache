"""Run one ES-centered Top-Arch trace with remote QKV LoRA and compressed KV."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

from . import config
from .metrics.netem import read_qdiscs
from .metrics.record import write_row
from .tx.lora_delta import LoRADeltaClient

ROLES = ("source", "target")
METHODS = ("full", "lru", "semcache")


def settings_for_run():
    from ..validation import config as serving
    from ..validation.e2e_inputs import resolve_settings

    serving.E2E_PAIR = config.PAIR
    serving.E2E_QA_JOB = config.QA_JOB
    if config.QA_REPORT is not None:
        serving.E2E_QA_REPORT = config.QA_REPORT
    serving.E2E_LORA_SOURCE_ADAPTER, target = config.ADAPTERS
    serving.E2E_LORA_TARGET_ADAPTERS = (target,)
    serving.E2E_REPAIR_FRACTION = config.REPAIR_FRACTION
    pilot = serving.E2E_PROFILES["semcache_policy_pilot"]
    case = {**pilot["scenarios"][0], "cache_mib": config.CACHE_MIB, "codec": "bitpack5"}
    serving.E2E_PROFILES["top_arch"] = {
        **pilot, "scenarios": [case], "repeats": config.REPEATS, "lora_stage": "fit",
    }
    os.environ["KV_TOP_E2E_PROFILE"] = "top_arch"
    return resolve_settings(serving)


def evaluate(peers, output, report):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    settings = settings_for_run()
    sys.path[:0] = [str(Path(settings["semcache_root"]) / "src"),
                   str(Path(settings["repo"]["path"]) / "baseline/crosskv/src")]

    import torch
    import transformers
    from semcache.edgelora.r5_semantic_index import SemanticIndex
    from semcache.semantic.encoder import TinyBERTSemanticEncoder
    from ..src.cache.kv_bitpack import KVBitpackCodec
    from ..src.cache.semcache_policy import SemCachePrefixPolicy
    from ..src.models.split_lora import SplitLoRARegistry, qkv_fingerprint
    from ..validation.e2e_inputs import artifact_manifest, qa_inputs, read, sha
    from ..validation.e2e_workload import summarize
    from ..validation.lora_transfer.fit import fit
    from ..validation.lora_transfer.replay import transfer_for
    from ..validation.reuse_experiment.request_schedule import make_reuse_trace
    from ..validation.semcache_smoke import TINYBERT_REVISION
    from ..validation.serving_e2e import add_quality, models_and_prompts, run_trace

    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Allocate one BF16 CUDA GPU")
    free, _ = torch.cuda.mem_get_info(device)
    if free < settings["minimum_free_gib"] * 2**30:
        raise RuntimeError(f"GPU free VRAM is {free / 2**30:.2f} GiB")
    torch.manual_seed(settings["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False

    target = config.ADAPTERS[1]
    route = settings["lora_routes"][target]
    sessions = {}
    for role, peer in zip(ROLES, peers, strict=True):
        endpoint = route[role]
        endpoint["adapter_sha256"] = qkv_fingerprint(Path(endpoint["path"]))
        sessions[endpoint["model_id"], endpoint["adapter_id"]] = LoRADeltaClient(
            peer, endpoint["adapter_sha256"],
        )

    @contextmanager
    def activate_calibration(model, endpoint):
        model_id, adapter = endpoint["model_id"], endpoint["adapter_id"]
        registry = SplitLoRARegistry({model_id: model}, sessions)
        with registry.activate(model_id, adapter) as (active, _):
            yield active

    qa, _, old = qa_inputs(settings["qa_report"], settings["pair"])
    if (sha(old["dataset"]) != settings["dataset_sha256"]
            or str(torch.__version__) != old["options"]["expected_torch"]
            or transformers.__version__ != old["options"]["expected_transformers"]):
        raise ValueError("QA dataset or runtime differs from calibration")

    write_row(report, {
        "kind": "settings", "serving": settings, "gpu": torch.cuda.get_device_name(device),
        "netem_before": read_qdiscs(output, "before"),
        "scope": "one node; ES initiates trace; TCP carries hidden states and QKV deltas; "
                 "TTFT starts at ES; bitpack5 stores cache on ES; fit and warmup excluded",
    })

    started = perf_counter()
    if config.MAPPER_ARTIFACT is None:
        _, _, _, cohort, prompts = models_and_prompts(settings, qa, old, device, load_runtime=False)
        fit(settings, {}, output / "mapper_fit.json", device, prompts, cohort,
            model_context=activate_calibration)
        artifact = output / "lora_artifacts" / target
    else:
        artifact = Path(config.MAPPER_ARTIFACT).resolve()
        base = Path(settings["artifacts"]["rarecache"])
        metadata = read(artifact / "calibration.json")
        for name, source in (("fit_examples_sha256", "fit_examples.json"),
                             ("base_metadata_sha256", "calibration.json")):
            if metadata[name] != sha(base / source):
                raise ValueError(f"Mapper calibration mismatch: {name}")
    route.update(artifact=str(artifact), manifest=artifact_manifest("rarecache", artifact))
    write_row(report, {"kind": "mapper", "artifact": str(artifact),
                       "preparation_seconds": perf_counter() - started})

    runtime, identities, snapshots, cohort, prompts = models_and_prompts(settings, qa, old, device)
    runtime.adapters = SplitLoRARegistry(runtime.models, sessions)
    pair = tuple(item.name for item in identities)
    tokenizer = runtime.tokenizers[pair[1]]
    profile = settings["profile"]
    case = profile["scenarios"][0]
    trace = make_reuse_trace(list(zip(cohort, prompts, strict=True)), tokenizer,
                             pair, case, profile, settings["seed"])
    adapter_for_model = dict(zip(pair, config.ADAPTERS, strict=True))
    trace = [replace(event, request=replace(
        event.request, adapter_id=adapter_for_model[event.request.model_id],
    )) for event in trace]
    budget = profile["new_tokens"]
    if max(len(event.request.token_ids) for event in trace) + budget > min(x.context for x in identities):
        raise ValueError("Selected trace exceeds model context")

    encoder = TinyBERTSemanticEncoder(
        model_id=settings["tinybert_dir"] or TinyBERTSemanticEncoder.DEFAULT_MODEL_ID,
        revision=TINYBERT_REVISION, local_files_only=True, device="cpu", dtype="float32",
    )

    def index():
        return SemanticIndex(encoder, clusters=1)

    end = runtime.models[pair[1]].generation_config.eos_token_id
    eos = {end} if isinstance(end, int) else set(end or ())
    model_bytes = torch.cuda.memory_allocated(device)
    mapper, _ = transfer_for("lora_fitted", settings, target, identities, snapshots, device)
    mapper_bytes = torch.cuda.memory_allocated(device) - model_bytes
    codec = KVBitpackCodec()
    replays = {name: [] for name in METHODS}

    def replay(method, events, tokens):
        cache_policy = SemCachePrefixPolicy.name if method == "semcache" else "lru"
        kind = "full" if method == "full" else "lora_fitted"
        return run_trace(runtime, kind, None if method == "full" else mapper, index,
                         events, {**case, "cache_policy": cache_policy}, tokens, codec)

    with torch.inference_mode():
        cross = next(event for event in trace if event.kind == "cross")
        producer = next(event for event in trace if event.request.request_id == cross.prefix_request_id)
        warm = [producer, cross]
        replay("full", warm, 2)
        warm_rows = replay("lru", warm, 2)
        if warm_rows[-1]["path"] != "cross_model_kv_hit":
            raise RuntimeError("Warmup did not exercise compressed cross-model reuse")

        for round_id in range(profile["repeats"]):
            order = METHODS if round_id % 2 == 0 else METHODS[::-1]
            for method in order:
                for session in sessions.values():
                    session.events.clear()
                runtime.sync()
                torch.cuda.reset_peak_memory_stats(device)
                started = perf_counter()
                rows = replay(method, trace, budget)
                runtime.sync()
                wall = perf_counter() - started
                add_quality(rows, trace, tokenizer, eos)
                frames = [frame for session in sessions.values() for frame in session.events]
                row = {
                    "kind": "replay", "method": method, "replay": round_id, "requests": rows,
                    "wall_seconds": wall, "requests_per_second": len(rows) / wall,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                    "model_allocated_bytes": model_bytes, "mapper_allocated_bytes": mapper_bytes,
                    "lora_round_trips": len(frames),
                    "hidden_bytes": sum(frame[1] for frame in frames),
                    "delta_bytes": sum(frame[2] for frame in frames),
                }
                write_row(report, row)
                replays[method].append(row)
                print(f"{method} replay {round_id}: {wall:.1f} s", flush=True)

    results = {method: summarize(rows, trace=trace, cache_capacity_bytes=config.CACHE_MIB << 20)[0]
               for method, rows in replays.items()}
    write_row(report, {"kind": "summary", "methods": results})


def main(output):
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.create_server((config.ES_IP, config.PORT + i)))
                     for i in range(len(ROLES))]
        peers = []
        for listener in listeners:
            listener.settimeout(config.SOCKET_TIMEOUT)
            peer, address = listener.accept()
            peers.append(stack.enter_context(peer))
            if address[0] != config.UD_IP:
                raise ValueError(f"Unexpected UD peer {address[0]}")
            peer.settimeout(config.SOCKET_TIMEOUT)
            peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with (output / "report.jsonl").open("x", encoding="utf-8") as report:
            evaluate(peers, output, report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

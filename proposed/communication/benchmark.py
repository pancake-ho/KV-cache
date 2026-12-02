"""Run one ES-centered Top-Arch trace with remote QKV LoRA and compressed KV."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

from . import cache_reuse_study, codec_study, config
from .metrics.netem import read_qdiscs
from .metrics.record import write_row
from .source_codec import QUESTIONS, select_cohort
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
    serving.MULTI_USER_ADAPTERS = config.ADAPTER_CHECKPOINTS
    serving.E2E_LORA_SOURCE_ADAPTER, target = config.ADAPTERS
    serving.E2E_LORA_TARGET_ADAPTERS = (target,)
    serving.E2E_REPAIR_FRACTION = config.REPAIR_FRACTION
    pilot = serving.E2E_PROFILES["semcache_policy_pilot"]
    case = {**pilot["scenarios"][0], "cache_mib": config.CACHE_MIB, "codec": "bitpack5"}
    profile = {**pilot, "scenarios": [case], "repeats": config.REPEATS, "lora_stage": "fit"}
    if config.MAIN_RUN is not None:
        profile["paper_run"] = config.MAIN_RUN
    if config.SOURCE_CODEC_DIAGNOSTIC or config.REPLAY_225121_QKV:
        profile.pop("reuse_experiment")
        profile.update(documents=len(QUESTIONS), questions_per_document=1, new_tokens=8)
        case.update(same_share=0.0, cross_share=1.0, reuse_count=1)
        if config.REPLAY_225121_QKV:
            profile["reference_job"] = 225121
            case["codec"] = config.REPLAY_225121_CODEC
        else:
            profile["source_codec_comparison"] = {
                "reference_job": 225121, "codecs": ["bf16", "bitpack5"],
            }
    elif config.DATASET == "hotpotqa":
        from ..validation.reuse_experiment.hotpotqa_cohort import DATASET, DATA_SHA256

        if config.HOTPOTQA_QUESTIONS < 1:
            raise ValueError("HOTPOTQA_QUESTIONS must be positive")
        profile.update(documents=config.HOTPOTQA_QUESTIONS, questions_per_document=1)
        profile.pop("reuse_experiment")
        profile["hotpotqa"] = {
            "dataset": DATASET, "path": str(Path(config.HOTPOTQA_PATH).expanduser().resolve()),
            "sha256": DATA_SHA256, "skip": config.HOTPOTQA_SKIP,
        }
        if config.PAPER_CODEC_STUDY:
            profile.update(new_tokens=config.PAPER_CODEC_NEW_TOKENS, codec_study=codec_study.METHODS)
            profile["hotpotqa"]["pool_size"] = config.HOTPOTQA_QUESTIONS
        elif config.PAPER_CACHE_REUSE:
            profile.update(new_tokens=config.CACHE_REUSE_NEW_TOKENS, cache_reuse={
                "requests_per_question": config.CACHE_REUSE_REQUESTS,
                "pressure_window": config.CACHE_REUSE_WINDOW,
                "capacities_mib": config.CACHE_REUSE_CAPACITIES_MIB,
            })
            profile["hotpotqa"]["pool_size"] = config.HOTPOTQA_QUESTIONS
        elif config.MAIN_RUN is not None:
            profile["hotpotqa"]["pool_size"] = 100
        case.update(same_share=0.0, cross_share=1.0,
                    reuse_count=config.CACHE_REUSE_REQUESTS if config.PAPER_CACHE_REUSE else 1)
    elif config.DATASET != "qasper":
        raise ValueError(f"Unknown Top-Arch dataset: {config.DATASET}")
    serving.E2E_PROFILES["top_arch"] = profile
    os.environ["KV_TOP_E2E_PROFILE"] = "top_arch"
    return resolve_settings(serving)


def paired_hit_traces(cross, target_model, target_adapter, *, compare_source_codecs=False):
    """Use the same consumer prompt in each path and prime only the cache paths."""
    native, full = [], []
    for event in cross:
        if event.kind == "producer":
            request = replace(event.request, model_id=target_model, adapter_id=target_adapter)
            native.append(replace(event, request=request))
        else:
            native.append(replace(event, kind="same"))
            full.append(replace(event, kind="cold", prefix_request_id=None))
    if compare_source_codecs:
        return {"full": full, "cross_model_bf16": cross, "cross_model_bitpack5": cross}
    return {"full": full, "target_native": native, "cross_model": cross}


def evaluate(peers, output, report):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    settings = settings_for_run()
    study = config.PAPER_CODEC_STUDY
    cache_reuse = settings["profile"].get("cache_reuse")
    capacities = (cache_reuse_study.capacities_by_method(cache_reuse["capacities_mib"])
                  if cache_reuse else {})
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
    from ..validation.e2e_workload import documents, make_trace, summarize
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

    compare_source_codecs = config.SOURCE_CODEC_DIAGNOSTIC
    frozen_cohort = compare_source_codecs or config.REPLAY_225121_QKV
    paired = frozen_cohort or "hotpotqa" in settings["profile"]
    if frozen_cohort:
        cohort = old["cohort"]
        selected = select_cohort(cohort, settings["qa_report_sha256"])
        limit = config.REPLAY_225121_MAX_QUESTIONS
        if limit is not None:
            # BF16 uses two bytes per element for each of K and V.
            bytes_per_token = max(
                model["layers"] * model["heads"] * model["width"] * 4
                for model in settings["models"].values()
            )
            max_prefix = (config.CACHE_MIB << 20) // bytes_per_token
            used = {row["document_sha256"] for row in selected}
            candidates = [
                row for row in cohort
                if row["document_sha256"] not in used
                and row["source_prefix_tokens"] <= max_prefix
            ]
            count = min(limit - len(selected), len(candidates))
            if count < 1:
                raise ValueError("No additional LongBench questions fit the BF16 cache")
            selected.extend(
                row for row, _ in documents(
                    candidates, [None] * len(candidates), count, settings["seed"],
                )
            )
            settings["profile"]["documents"] = len(selected)
            print(f"LongBench QA: {len(selected)} questions ({count} added)", flush=True)
        old = {**old, "cohort": selected}

    started = perf_counter()
    if (study or cache_reuse) and config.MAPPER_ARTIFACT is None:
        raise ValueError("This experiment requires a fitted mapper artifact")
    if config.MAPPER_ARTIFACT is None:
        _, _, _, cohort, prompts = models_and_prompts(settings, qa, old, device, load_runtime=False)
        fit(settings, {}, output / "mapper_fit.json", device, prompts, cohort,
            model_context=activate_calibration)
        artifact = output / "lora_artifacts" / target
    else:
        artifact = Path(config.MAPPER_ARTIFACT).resolve()
        base = Path(settings["artifacts"]["rarecache"])
        metadata = read(artifact / "calibration.json")
        if cache_reuse and metadata.get("source_kv_codec") != "bitpack5":
            raise ValueError("Cache reuse study requires a mapper fitted on bitpack5 source KV")
        for name, source in (("fit_examples_sha256", "fit_examples.json"),
                             ("base_metadata_sha256", "calibration.json")):
            if metadata[name] != sha(base / source):
                raise ValueError(f"Mapper calibration mismatch: {name}")
    route.update(artifact=str(artifact), manifest=artifact_manifest("rarecache", artifact))
    if cache_reuse:
        write_row(report, {
            "kind": "settings", "serving": settings, "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "qdisc_before": read_qdiscs(output, "before"),
            "workload": "one producer and repeated identical QA per prefix; interleaved groups",
            "scope": "ES GPU cache, UD CPU LoRA delta over TCP, single host",
        })
    write_row(report, {"kind": "mapper", "artifact": str(artifact),
                       "preparation_seconds": perf_counter() - started})

    if study:
        if metadata.get("source_kv_codec", "raw") != "raw":
            raise ValueError("The existing mapper must have been fitted on BF16 source KV")
        started = perf_counter()
        _, _, _, fit_cohort, fit_prompts = models_and_prompts(
            settings, qa, old, device, load_runtime=False,
        )
        fit_report = {}
        fit_settings = {
         **settings,
         "lora_routes": {target: {role: route[role] for role in ROLES}},
        }
        fit(fit_settings, fit_report, output / "mapper_fit.json", device, fit_prompts, fit_cohort,
         model_context=activate_calibration, source_kv_codec="bitpack5")
        refitted_artifact = output / "lora_artifacts" / target
        refitted_route = {
            **route, "artifact": str(refitted_artifact),
            "manifest": fit_report["fitted_routes"][target]["manifest"],
        }
        write_row(report, {
            "kind": "mapper", "artifact": str(refitted_artifact), "fit_codec": "bitpack5",
            "manifest": refitted_route["manifest"], "preparation_seconds": perf_counter() - started,
        })

    runtime, identities, snapshots, cohort, prompts = models_and_prompts(settings, qa, old, device)
    runtime.adapters = SplitLoRARegistry(runtime.models, sessions)
    pair = tuple(item.name for item in identities)
    tokenizer = runtime.tokenizers[pair[1]]
    profile = settings["profile"]
    case = profile["scenarios"][0]
    selected = list(zip(cohort, prompts, strict=True))
    if cache_reuse:
        trace = cache_reuse_study.make_pressure_trace(
            selected, tokenizer, pair, case, cache_reuse, settings["seed"],
        )
    elif paired:
        trace = make_trace(selected, tokenizer, pair, case, 1, settings["seed"])
    else:
        trace = make_reuse_trace(selected, tokenizer, pair, case, profile, settings["seed"])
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
    mapper = None
    if not (study or cache_reuse):
        mapper, _ = transfer_for("lora_fitted", settings, target, identities, snapshots, device)
    codec = KVBitpackCodec()
    traces = (paired_hit_traces(trace, pair[1], target, compare_source_codecs=compare_source_codecs)
              if paired else dict.fromkeys(METHODS, trace))
    if study:
        traces = {name: traces[method[0]] for name, method in codec_study.METHODS.items()}
    if cache_reuse:
        traces = {name: traces["full"] if name == "full" else trace for name in capacities}
    methods = tuple(traces)
    replays = {name: [] for name in methods}
    expected_paths = {"full": "full_recompute", "target_native": "native_kv_hit",
                      "cross_model": "cross_model_kv_hit",
                      "cross_model_bf16": "cross_model_kv_hit",
                      "cross_model_bitpack5": "cross_model_kv_hit"}

    if study:
        expected_paths.update({name: expected_paths[method[0]]
                               for name, method in codec_study.METHODS.items()})
    if cache_reuse:
        expected_paths.update({name: "cross_model_kv_hit" for name in capacities if name != "full"})

    def mapper_for(method):
        if cache_reuse:
            if method == "full":
                return None
            return transfer_for("lora_fitted", settings, target, identities, snapshots, device)[0]
        if not study:
            return mapper
        fitted_codec = codec_study.METHODS[method][2]
        if fitted_codec is None:
            return None
        selected_route = refitted_route if fitted_codec == "bitpack5" else route
        fitted_settings = {**settings, "lora_routes": {target: selected_route}}
        transfer, _ = transfer_for("lora_fitted", fitted_settings, target, identities, snapshots, device)
        if method == "cross_model_target_bitpack5":
            transfer.mapper = codec_study.MappedTargetBitpack(transfer.mapper, codec)
        return transfer

    def replay(method, events, tokens, active_mapper):
        if cache_reuse and method != "full":
            replay_case = {**case, "cache_mib": capacities[method], "cache_policy": "lru"}
            return run_trace(runtime, "lora_fitted", active_mapper, index, events,
                             replay_case, tokens, codec)
        if study:
            trace_name, stored_codec, _ = codec_study.METHODS[method]
            kind = {"full": "full", "target_native": "exact"}.get(trace_name, "lora_fitted")
            replay_case = {**case, "cache_policy": "lru", "codec": stored_codec or "raw"}
            replay_codec = codec if stored_codec == "bitpack5" else None
            return run_trace(runtime, kind, active_mapper, index, events, replay_case, tokens, replay_codec)

        cache_policy = SemCachePrefixPolicy.name if method == "semcache" else "lru"
        kind = {"full": "full", "target_native": "exact"}.get(method, "lora_fitted")
        transfer = None if kind in {"full", "exact"} else active_mapper
        replay_case = {**case, "cache_policy": cache_policy}
        replay_codec = None if replay_case["codec"] == "raw" else codec
        if method == "cross_model_bf16":
            replay_case["codec"] = "raw"
            replay_codec = None
        return run_trace(runtime, kind, transfer, index, events, replay_case, tokens, replay_codec)

    with torch.inference_mode():
        cross = next(event for event in trace if event.kind == "cross")
        producer = next(event for event in trace if event.request.request_id == cross.prefix_request_id)
        warm = [producer, cross]
        if paired:
            warm_traces = paired_hit_traces(
                warm, pair[1], target, compare_source_codecs=compare_source_codecs,
            )
            if study:
                warm_traces = {name: warm_traces[method[0]]
                               for name, method in codec_study.METHODS.items()}
            if cache_reuse:
                warm_traces = {name: warm_traces["full"] if name == "full" else warm
                               for name in capacities}
            for method, events in warm_traces.items():
                active_mapper = mapper_for(method)
                if replay(method, events, 2, active_mapper)[-1]["path"] != expected_paths[method]:
                    raise RuntimeError(f"Warmup did not exercise {method}")
                del active_mapper
        else:
            replay("full", warm, 2, mapper)
            if replay("lru", warm, 2, mapper)[-1]["path"] != "cross_model_kv_hit":
                raise RuntimeError("Warmup did not exercise compressed cross-model reuse")

        for round_id in range(profile["repeats"]):
            order = methods if round_id % 2 == 0 else methods[::-1]
            for method in order:
                events = traces[method]
                if study or cache_reuse:
                    torch.cuda.empty_cache()
                active_mapper = mapper_for(method)
                for session in sessions.values():
                    session.events.clear()
                runtime.sync()
                mapper_bytes = torch.cuda.memory_allocated(device) - model_bytes
                torch.cuda.reset_peak_memory_stats(device)
                started = perf_counter()
                rows = replay(method, events, budget, active_mapper)
                runtime.sync()
                wall = perf_counter() - started
                if paired and not cache_reuse:
                    for row, event in zip(rows, events, strict=True):
                        if event.kind != "producer" and row["path"] != expected_paths[method]:
                            raise RuntimeError(f"{row['request_id']}: expected {method}, got {row['path']}")
                add_quality(rows, events, tokenizer, eos)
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
                if paired:
                    row["producer_setup_ms"] = sum(
                        item["application_ms"] for item in rows if item["kind"] == "producer"
                    )
                if compare_source_codecs:
                    row["source_kv_codec"] = {"full": None, "cross_model_bf16": "bf16",
                                              "cross_model_bitpack5": "bitpack5"}[method]
                if study:
                    row["kv_codec"], row["mapper_fit_codec"] = codec_study.METHODS[method][1:]
                if cache_reuse:
                    row["cache_capacity_mib"] = capacities[method]
                    row["kv_codec"] = "bitpack5" if method != "full" else None
                    row["mapper_fit_codec"] = row["kv_codec"]
                del active_mapper
                write_row(report, row)
                replays[method].append(row)
                print(f"{method} replay {round_id}: {wall:.1f} s", flush=True)

    results = {}
    for method, rows in replays.items():
        capacity = capacities.get(method, config.CACHE_MIB)
        summarize_trace = not paired or (cache_reuse and capacity is not None)
        entry, _ = summarize(
            rows, trace=traces[method] if summarize_trace else None,
            cache_capacity_bytes=None if capacity is None else capacity << 20,
        )
        if cache_reuse:
            cache_reuse_study.summarize_pressure(entry, rows, traces[method], capacity)
        results[method] = entry
    summary = {"kind": "summary", "methods": results}
    if study:
        for method, entry in results.items():
            entry["cache_entry_bytes_p50"] = codec_study.entry_bytes_p50(replays[method])
        summary["paired"] = codec_study.paired_metrics(replays, settings["seed"])
    write_row(report, summary)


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

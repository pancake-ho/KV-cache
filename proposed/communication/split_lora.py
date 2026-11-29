"""Check the production request path against local PEFT with no KV reuse."""
from dataclasses import replace
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

from . import config
from .metrics.record import write_row


def trace(runtime, model, request):
    from ..src.models.split_lora import QKV
    from ..src.serving.engine import ServingEngine

    qkv, logits, handles = [], [], []

    def capture_qkv(module, args, output):
        qkv.append(output.detach().float().cpu())

    def capture_logits(module, args, output):
        logits.append(output.logits[0, -1].detach().float().cpu())

    try:
        handles.append(model.register_forward_hook(capture_logits))
        for layer in model.model.layers:
            for name in QKV:
                handles.append(getattr(layer.self_attn, name).register_forward_hook(capture_qkv))
        row = ServingEngine(runtime).serve(request, 2)
    finally:
        for handle in handles:
            handle.remove()
    return row, logits, qkv


def check(peer, role, adapter):
    import torch
    from peft import PeftModel
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..src.models.qwen3 import QwenRuntime
    from ..src.models.split_lora import SplitLoRARegistry, read_qkv_fixture
    from ..src.serving.request import Request
    from ..validation import config as serving
    from ..validation.e2e_inputs import locate_qa, qa_inputs
    from .tx.lora_delta import LoRADeltaClient

    model_id, _, directory = serving.MULTI_USER_ADAPTERS[adapter]
    qa_path = config.QA_REPORT or serving.E2E_QA_REPORT or locate_qa(
        serving.E2E_RESULTS, config.QA_JOB,
    )
    _, qa, _ = qa_inputs(qa_path, config.PAIR)
    if qa["models"][role]["name"] != model_id:
        raise ValueError("Adapter and model snapshot differ")
    snapshot = qa["model_snapshots"][role]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Allocate a BF16-capable CUDA GPU")
    free, _ = torch.cuda.mem_get_info(0)
    required = serving.E2E_MIN_FREE_GIB.get(model_id, 5)
    if free < required * 2**30:
        raise RuntimeError(f"{model_id}: need {required} GiB free, got {free / 2**30:.2f}")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda:0"

    cfg, weights, fingerprint = read_qkv_fixture(directory, model_id)
    client = LoRADeltaClient(peer, fingerprint)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    ids = tuple(tokenizer.encode(config.SPLIT_LORA_PROMPT, add_special_tokens=True))
    request = Request(f"split-{role}", "ud", model_id, config.SPLIT_LORA_PROMPT,
                      ids, adapter_id=adapter)
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=torch.bfloat16, local_files_only=True,
    ).to(device).eval()
    tokenizers = {model_id: tokenizer}

    with TemporaryDirectory(prefix="qkv-peft-reference-") as tmp:
        fixture = Path(tmp)
        (fixture / "adapter_config.json").write_text(json.dumps(cfg))
        save_file(weights, str(fixture / "adapter_model.safetensors"))
        local = PeftModel.from_pretrained(base, str(fixture), local_files_only=True).eval()
    del weights

    with torch.inference_mode():
        adapted = local.get_base_model()
        reference = QwenRuntime({model_id: adapted}, tokenizers, device)
        ref_row, ref_logits, ref_qkv = trace(reference, adapted, replace(request, adapter_id=None))
        del reference, adapted
        base = local.unload().eval()
        del local
        models = {model_id: base}
        registry = SplitLoRARegistry(models, {(model_id, adapter): client})
        split = QwenRuntime(models, tokenizers, device, adapters=registry)
        row, logits, qkv = trace(split, base, request)

    layers = len(base.model.layers)
    if [event[0] for event in client.events] != list(range(layers)) * 2:
        raise RuntimeError("Expected one QKV exchange per layer for prefill and decode")
    if len(ref_logits) != 2 or len(logits) != 2 or len(ref_qkv) != 6 * layers or len(qkv) != 6 * layers:
        raise RuntimeError("Incomplete local or split trace")

    def relative(expected, actual):
        return float((actual - expected).norm() / expected.norm().clamp_min(1e-12))

    phases = []
    for step, phase in enumerate(("prefill", "decode")):
        start = step * 3 * layers
        end = start + 3 * layers
        qkv_error = max(relative(a, b) for a, b in zip(
            ref_qkv[start:end], qkv[start:end], strict=True,
        ))
        logits_error = relative(ref_logits[step], logits[step])
        top1 = ref_row["generated_ids"][step] == row["generated_ids"][step]
        same_prefix = ref_row["generated_ids"][:step] == row["generated_ids"][:step]
        events = client.events[step * layers:(step + 1) * layers]
        phases.append(dict(
            phase=phase, top1_match=top1, same_decode_prefix=same_prefix,
            qkv_max_rel_l2=qkv_error, logits_rel_l2=logits_error,
            round_trips=len(events), hidden_bytes=sum(x[1] for x in events),
            delta_bytes=sum(x[2] for x in events),
            passed=top1 and same_prefix and qkv_error <= config.SPLIT_LORA_TOLERANCE
                   and logits_error <= config.SPLIT_LORA_TOLERANCE,
        ))
    return {"kind": "split_lora_check", "model": model_id, "adapter": adapter,
            "fixture_sha256": fingerprint, "gpu": torch.cuda.get_device_name(0),
            "prompt_tokens": len(ids), "phases": phases}


def main(role, adapter, output):
    with socket.create_server((config.ES_IP, config.PORT)) as listener:
        listener.settimeout(config.SOCKET_TIMEOUT)
        peer, address = listener.accept()
        with peer:
            if address[0] != config.UD_IP:
                raise ValueError(f"Unexpected UD address: {address[0]}")
            peer.settimeout(config.SOCKET_TIMEOUT)
            peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            row = check(peer, role, adapter)
    with (Path(output) / "report.jsonl").open("a", encoding="utf-8") as report:
        write_row(report, row)
    print(json.dumps(row), flush=True)
    if not all(phase["passed"] for phase in row["phases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main(*sys.argv[1:])

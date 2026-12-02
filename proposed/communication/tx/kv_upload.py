"""Prefill real Source KV and compare raw BF16 and bitpack5 over the UD uplink."""

from hashlib import sha256
import os
from pathlib import Path
from random import Random
import socket
from statistics import median
import sys
from time import perf_counter

from .. import config
from ..metrics.hardware import clock_snapshot
from ..metrics.netem import read_qdiscs
from ..metrics.record import write_row
from ..protocol import HEADER
from ..rx.kv_upload import read_control, send_control
from .transport import connect_to_es, encode_kv, send_frame


def choose_prefixes(tokenizer, count):
    """Choose fixed HotpotQA context text, without question or answer tokens."""
    from pyarrow.parquet import read_table

    rows = read_table(config.HOTPOTQA_PATH, columns=["id", "context"]).to_pylist()
    Random(2026).shuffle(rows)
    selected = []
    for row in rows:
        context = row["context"]
        text = "\n\n".join(
            f"[{title}]\n{''.join(sentences)}"
            for title, sentences in zip(context["title"], context["sentences"], strict=True)
        )
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if 2048 <= len(tokens) <= 3400:
            selected.append((row["id"], tokens))
            if len(selected) == count:
                return selected
    raise ValueError(f"Found only {len(selected)} HotpotQA prefixes in the requested token range")


def upload(peer, layers, codec, *, object_metadata=None):
    started = perf_counter()
    timings = {}
    chunks, layout, packed = encode_kv(layers, codec, None, timings=timings)
    sizes = [chunk.nbytes for chunk in chunks]
    size = sum(sizes)
    expected = (codec.encoded_size(layers) if codec else
                sum(t.numel() * t.element_size() for pair in layers for t in pair))
    if size != expected:
        raise RuntimeError(f"Serialized KV size {size} differs from {expected}")
    send_control(peer, {
        **({"object": object_metadata, "encode_ms": timings["encode_ms"]} if object_metadata else {}),
        "codec": "bitpack5" if codec else "bf16",
        "chunk_bytes": sizes,
        "wire_layout": [(list(shape), str(dtype)) for shape, dtype, _ in layout],
        "logical_shapes": [list(shape) for _, shape, _ in packed],
    })
    if read_control(peer) != {"ready": True}:
        raise RuntimeError("ES did not accept the KV metadata")
    tcp_started = perf_counter()
    send_frame(peer, chunks, size)
    delivery = read_control(peer)
    tcp_ms = (perf_counter() - tcp_started) * 1000
    receipt = read_control(peer)
    total_ms = (perf_counter() - started) * 1000
    if delivery["received_bytes"] != size or receipt["staged_bytes"] != size:
        raise RuntimeError("ES byte counts differ from UD payload size")
    return {
        **timings, **delivery, **receipt,
        "payload_bytes": size, "tcp_data_frame_bytes": size + HEADER.size, "tcp_ack_ms": tcp_ms,
        "send_to_gpu_ready_ms": total_ms, "payload_goodput_mbps": size * 8 / (tcp_ms * 1000),
    }


def main(output):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ...src.cache.kv_bitpack import KVBitpackCodec
    from ...src.models.qwen3 import QwenRuntime

    if not torch.cuda.is_bf16_supported() or torch.cuda.device_count() != 1:
        raise RuntimeError("Allocate one BF16-capable CUDA GPU")
    if "KV_UPLINK_SOURCE_SNAPSHOT" not in os.environ:
        raise ValueError("Set KV_UPLINK_SOURCE_SNAPSHOT to the local Qwen3-1.7B snapshot")
    snapshot = Path(os.environ["KV_UPLINK_SOURCE_SNAPSHOT"]).resolve()
    model_id, adapter = config.MODEL_17B, config.MEDQA_QKV_ADAPTERS[0]
    _, _, adapter_dir = config.ADAPTER_CHECKPOINTS[adapter]
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot), local_files_only=True, torch_dtype=torch.bfloat16,
    ).eval().to(device)
    model.config._commit_hash = snapshot.name
    runtime = QwenRuntime({model_id: model}, {model_id: tokenizer}, device)
    identity = runtime.adapters.load(model_id, adapter, adapter_dir)
    prefixes = choose_prefixes(tokenizer, 5)
    codec = KVBitpackCodec()
    samples = {"bf16": [], "bitpack5": []}
    with connect_to_es(config.ES_IP, config.UD_IP, config.PORT) as peer, (
        output / "report.jsonl"
    ).open("x", encoding="utf-8") as report, runtime.adapters.activate(model_id, adapter) as (active, _):
        peer.settimeout(config.SOCKET_TIMEOUT)
        peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        write_row(report, {
            "kind": "settings", "rate_ud": os.environ["KV_UPLINK_RATE"], "rate_es": "unlimited",
            "link_delay": config.NETEM_DELAY, "model": model_id, "snapshot": str(snapshot),
            "adapter_sha256": identity["adapter_sha256"], "qdisc_before": read_qdiscs(output, "before"),
            "clock_snapshot": clock_snapshot(), "dataset": str(config.HOTPOTQA_PATH),
            "scope": "single host and one shared GPU; UD local GPU PEFT prefill; ES GPU byte staging",
        })
        for index, (prefix_id, tokens) in enumerate(prefixes):
            runtime.sync()
            started = perf_counter()
            result = runtime.forward(active, tokens, 0)
            layers = runtime.layers(active, result.past_key_values, len(tokens))
            runtime.sync()
            prefill_ms = (perf_counter() - started) * 1000
            order = (("bf16", None), ("bitpack5", codec))
            if index % 2:
                order = order[::-1]
            for name, active_codec in order:
                row = upload(peer, layers, active_codec)
                if index:
                    row.update(prefix_id=prefix_id, prefix_tokens=len(tokens), codec=name,
                               token_sha256=sha256(repr(tokens).encode()).hexdigest(),
                               ud_prefill_ms=prefill_ms)
                    write_row(report, {"kind": "upload", **row})
                    samples[name].append(row)
                    print(f"{name} {len(tokens)} tokens {row['send_to_gpu_ready_ms']:.0f} ms", flush=True)
            del result, layers
        send_control(peer, None)
        write_row(report, {
            "kind": "summary", "prefixes": len(prefixes) - 1,
            "clock_snapshot": clock_snapshot(),
            "methods": {name: {f"{key}_p50": median(r[key] for r in rows) for key in (
                "payload_bytes", "encode_ms", "dtoh_ms", "tcp_ack_ms", "payload_goodput_mbps",
                "gpu_stage_ms", "send_to_gpu_ready_ms",
            )} for name, rows in samples.items()},
        })


if __name__ == "__main__":
    main(Path(sys.argv[1]))

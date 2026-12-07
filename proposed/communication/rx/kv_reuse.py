"""Admit a directly uploaded KV object into the ES serving cache."""

from hashlib import sha256
import json
from time import perf_counter

from ..protocol import MAX_BYTES
from .kv_upload import read_control, send_control
from .transport import decode_kv, receive_frame


def prefix_digest(tokens):
    return sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


class UploadedPrefix:
    def __init__(self, peer, source, identity, device):
        self.peer, self.source, self.identity, self.device = peer, source, identity, device

    def __call__(self, cache, request):
        import torch
        from ...src.cache.kv_bitpack import BITS, PackedLayer
        from ...src.cache.prefix import Entry

        started = perf_counter()
        fingerprint = self.source["adapter_sha256"]
        if (request.model_id, request.adapter_id) != (
            self.source["model_id"], self.source["adapter_id"],
        ):
            raise ValueError("Upload producer is outside the configured source route")

        tokens = request.token_ids
        identity = {
            "request_id": request.request_id, "prefix_sha256": prefix_digest(tokens),
            "source_model": request.model_id, "source_revision": self.identity.revision,
            "adapter_sha256": fingerprint,
        }
        send_control(self.peer, {**identity, "token_ids": tokens})
        header = read_control(self.peer)
        codec = "bitpack5" if cache.codec is not None else "bf16"
        if header["codec"] != codec or any(
            header["object"].get(key) != value for key, value in identity.items()
        ):
            raise ValueError("Received object identity differs from the requested prefix")

        layer_count = self.identity.layers
        width = self.identity.heads * self.identity.width
        shape = (1, self.identity.heads, len(tokens), self.identity.width)
        packed = codec == "bitpack5"
        if packed:
            payload_width = width * BITS // 8
            sizes = [2 * len(tokens) * payload_width, 2 * len(tokens) * 4] * layer_count
            layout = [((2, len(tokens), payload_width), torch.uint8),
                      ((2, len(tokens)), torch.float32)] * layer_count
            logical_shapes = [list(shape)] * layer_count
        else:
            sizes = [len(tokens) * width * 2] * (2 * layer_count)
            layout = [(shape, torch.bfloat16)] * (2 * layer_count)
            logical_shapes = []
        expected_bytes = sum(sizes)
        if header["chunk_bytes"] != sizes or not 0 < expected_bytes <= min(MAX_BYTES, cache.capacity_bytes):
            raise ValueError("Invalid uploaded KV shape or cache budget")
        if header["logical_shapes"] != logical_shapes:
            raise ValueError("Invalid uploaded logical KV tensor shape")
        if header["wire_layout"] != [[list(dimensions), str(dtype)] for dimensions, dtype in layout]:
            raise ValueError("Invalid uploaded KV wire layout")

        buffers = [bytearray(size) for size in sizes]
        send_control(self.peer, {"ready": True})
        receiving = perf_counter()
        receive_frame(self.peer, buffers, expected_bytes)
        receive_ms = (perf_counter() - receiving) * 1000
        send_control(self.peer, {"received_bytes": expected_bytes, "receive_ms": receive_ms})
        staging = perf_counter()
        layers, _ = decode_kv(
            buffers, [(dimensions, dtype, self.device) for dimensions, dtype in layout],
            (), None, False,
        )
        if packed:
            layers = tuple(PackedLayer(payload, scales, shape, torch.bfloat16) for payload, scales in layers)
        torch.cuda.synchronize(self.device)
        stage_ms = (perf_counter() - staging) * 1000

        admission = perf_counter()
        cluster_id = cache.index.assign(request.text)["cluster_id"]
        clock_start = perf_counter()
        policy = cache.policy
        metrics = {"policy": "lru" if policy is None else policy.name}
        if policy is not None:
            policy.observe(request, fingerprint)
            metrics["observation_ms"] = (perf_counter() - clock_start) * 1000
            policy_start = perf_counter()
            accepted = policy.admit(request, fingerprint, expected_bytes, cache.entries)
            metrics["admission_policy_ms"] = (perf_counter() - policy_start) * 1000
        else:
            accepted = True
        if accepted:
            cache.admit(Entry(request, layers, expected_bytes, fingerprint), cluster_id, metrics=metrics)
        else:
            metrics["admission"] = "below_policy_threshold"
        stored = metrics.get("admission") == "stored"
        if stored and cache.entries[request.request_id].size_bytes != expected_bytes:
            raise RuntimeError("Uploaded cache entry size differs from the payload")
        if not stored and policy is None:
            raise RuntimeError("Uploaded object was not admitted")
        admit_ms = (perf_counter() - admission) * 1000
        send_control(self.peer, {"staged_bytes": expected_bytes, "gpu_stage_ms": stage_ms})
        elapsed = (perf_counter() - started) * 1000
        return {
            "request_id": request.request_id, "path": "uploaded_source" if stored else "upload_rejected",
            "reused_from": None,
            "application_ms": elapsed, "resident_kv_bytes": cache.bytes,
            "cache_policy_metrics": metrics,
            "source_upload": {
                "request_id": request.request_id, "prefix_sha256": identity["prefix_sha256"],
                "payload_bytes": expected_bytes,
                "payload_receive_mbps": expected_bytes * 8 / (receive_ms * 1000),
                "ud_prefill_ms": header["object"]["prefill_ms"],
                "ud_encode_ms": header["encode_ms"], "es_receive_ms": receive_ms,
                "es_gpu_stage_ms": stage_ms, "es_admit_ms": admit_ms, "source_ready_ms": elapsed,
            },
        }

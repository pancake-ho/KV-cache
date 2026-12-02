"""Admit the received bitpack5 object directly into the ES serving cache."""

from hashlib import sha256
import json
from time import perf_counter

from ..protocol import MAX_BYTES
from .kv_upload import read_control, send_control
from .transport import receive_frame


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
        if not cache.codec or (request.model_id, request.adapter_id) != (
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
        if header["codec"] != "bitpack5" or any(
            header["object"].get(key) != value for key, value in identity.items()
        ):
            raise ValueError("Received object identity differs from the requested prefix")

        layer_count = self.identity.layers
        width = self.identity.heads * self.identity.width
        shape = (1, self.identity.heads, len(tokens), self.identity.width)
        payload_width = width * BITS // 8
        sizes = [2 * len(tokens) * payload_width, 2 * len(tokens) * 4] * layer_count
        expected_bytes = sum(sizes)
        if header["chunk_bytes"] != sizes or not 0 < expected_bytes <= min(MAX_BYTES, cache.capacity_bytes):
            raise ValueError("Invalid uploaded KV shape or cache budget")
        if header["logical_shapes"] != [list(shape)] * layer_count:
            raise ValueError("Invalid uploaded logical KV tensor shape")
        expected_layout = [
            [[2, len(tokens), payload_width], "torch.uint8"], [[2, len(tokens)], "torch.float32"],
        ] * layer_count
        if header["wire_layout"] != expected_layout:
            raise ValueError("Invalid uploaded KV wire layout")

        buffers = [bytearray(size) for size in sizes]
        send_control(self.peer, {"ready": True})
        receiving = perf_counter()
        receive_frame(self.peer, buffers, expected_bytes)
        receive_ms = (perf_counter() - receiving) * 1000
        send_control(self.peer, {"received_bytes": expected_bytes, "receive_ms": receive_ms})
        staging = perf_counter()
        packed = []
        for i in range(layer_count):
            payload = torch.frombuffer(buffers[2 * i], dtype=torch.uint8).reshape(2, len(tokens), payload_width)
            scales = torch.frombuffer(buffers[2 * i + 1], dtype=torch.float32).reshape(2, len(tokens))
            packed.append(PackedLayer(payload.to(self.device), scales.to(self.device), shape, torch.bfloat16))
        torch.cuda.synchronize(self.device)
        stage_ms = (perf_counter() - staging) * 1000

        admission = perf_counter()
        cluster_id = cache.index.assign(request.text)["cluster_id"]
        metrics = {"policy": "lru"}
        cache.admit(Entry(request, tuple(packed), expected_bytes, fingerprint), cluster_id, metrics=metrics)
        if metrics.get("admission") != "stored" or cache.entries[request.request_id].size_bytes != expected_bytes:
            raise RuntimeError("Uploaded object was not admitted")
        admit_ms = (perf_counter() - admission) * 1000
        send_control(self.peer, {"staged_bytes": expected_bytes, "gpu_stage_ms": stage_ms})
        elapsed = (perf_counter() - started) * 1000
        return {
            "request_id": request.request_id, "path": "uploaded_source", "reused_from": None,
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

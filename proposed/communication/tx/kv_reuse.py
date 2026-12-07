"""Generate the requested prefix on the UD and send its actual GPU KV."""

import os
from pathlib import Path
import socket
from time import perf_counter

from .. import config
from ..system_comparison import SYSTEM_ARMS
from ..rx.kv_reuse import prefix_digest
from ..rx.kv_upload import read_control
from .kv_upload import upload
from .transport import connect_to_es


class LocalSourceLoRA:
    """Use the same FP32 QKV-delta math locally on the UD as the split CPU worker."""

    def __init__(self, directory, model_id):
        from ...src.models.split_lora import KEY, read_qkv_fixture

        config, weights, self.adapter_sha256 = read_qkv_fixture(directory, model_id)
        self.weights = {KEY.search(key).groups(): tensor.float() for key, tensor in weights.items()}
        self.scale = config["lora_alpha"] / config["r"]

    def exchange(self, layer, hidden, widths):
        from torch.nn.functional import linear
        from ...src.models.split_lora import QKV

        host = hidden.detach().cpu().float()
        return tuple(
            linear(linear(host, self.weights[str(layer), projection, "A"]),
                   self.weights[str(layer), projection, "B"]) * self.scale
            for projection in QKV
        )


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    from transformers import AutoModelForCausalLM

    from ...src.cache.kv_bitpack import KVBitpackCodec
    from ...src.models.qwen3 import QwenRuntime
    from ...src.models.split_lora import SplitLoRARegistry

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model_id, adapter = config.MODEL_17B, config.ADAPTERS[0]
    _, _, directory = config.ADAPTER_CHECKPOINTS[adapter]
    snapshot = Path(os.environ["KV_UPLINK_SOURCE_SNAPSHOT"]).resolve(strict=True)
    uplink_mbps = int(config.KV_REUSE_RATE.removesuffix("mbit"))
    device = torch.device("cuda:0")
    storage_codec, _ = SYSTEM_ARMS[config.SYSTEM_ARM] if config.SYSTEM_ARM else ("bitpack5", None)
    codec = None if storage_codec == "raw" else KVBitpackCodec()
    with connect_to_es(config.ES_IP, config.UD_IP, config.KV_REUSE_PORT) as peer:
        peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        lora = LocalSourceLoRA(directory, model_id)
        model = AutoModelForCausalLM.from_pretrained(
            str(snapshot), local_files_only=True, torch_dtype=torch.bfloat16,
        ).eval().to(device)
        models = {model_id: model}
        registry = SplitLoRARegistry(models, {(model_id, adapter): lora})
        runtime = QwenRuntime(models, {}, device, adapters=registry)
        while True:
            peer.settimeout(None)
            job = read_control(peer)
            if job is None:
                break
            peer.settimeout(config.SOCKET_TIMEOUT)
            tokens = tuple(job.pop("token_ids"))
            if len(tokens) < 3 or not all(type(token) is int and 0 <= token < model.config.vocab_size
                                          for token in tokens):
                raise ValueError("Invalid token IDs for source prefill")
            if (job["prefix_sha256"] != prefix_digest(tokens)
                    or job["source_model"] != model_id or job["source_revision"] != snapshot.name
                    or job["adapter_sha256"] != lora.adapter_sha256):
                raise ValueError("UD source does not match the scheduled KV object")
            with registry.activate(model_id, adapter) as (active, _):
                runtime.sync()
                started = perf_counter()
                result = runtime.forward(active, tokens, 0)
                layers = runtime.layers(active, result.past_key_values, len(tokens))
                runtime.sync()
                prefill_ms = (perf_counter() - started) * 1000
            row = upload(peer, layers, codec, object_metadata={**job, "prefill_ms": prefill_ms})
            if row["payload_goodput_mbps"] > 1.05 * uplink_mbps:
                raise RuntimeError(f"Traffic exceeded the configured {uplink_mbps} Mbps KV uplink limit")
            print(f"Uploaded {job['request_id']} ({len(tokens)} tokens) "
                  f"at {row['payload_goodput_mbps']:.1f} Mbps", flush=True)
            del result, layers


if __name__ == "__main__":
    main()

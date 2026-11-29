"""QKV-only checkpoint selection and request-scoped remote LoRA activation."""
from contextlib import contextmanager
from hashlib import sha256
import json
import re
from threading import RLock

from .lora import adapter_fingerprint

QKV = ("q_proj", "k_proj", "v_proj")
KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.([qkv]_proj)\.lora_([AB])\.weight$")


def qkv_fingerprint(directory):
    original = bytes.fromhex(adapter_fingerprint(directory))
    return sha256(b"qkv-fixture-v1:" + original).hexdigest()


def read_qkv_fixture(directory, model_id):
    from safetensors.torch import load_file

    cfg = json.loads((directory / "adapter_config.json").read_text())
    special = ("use_dora", "use_rslora", "use_qalora", "modules_to_save",
               "rank_pattern", "alpha_pattern", "lora_bias", "fan_in_fan_out",
               "alora_invocation_tokens", "layer_replication")
    if (cfg["base_model_name_or_path"] != model_id or cfg["peft_type"] != "LORA"
            or cfg.get("bias") != "none" or any(cfg.get(key) for key in special)):
        raise ValueError("Unsupported LoRA fixture config")
    all_weights = load_file(str(directory / "adapter_model.safetensors"), device="cpu")
    weights = {key: value for key, value in all_weights.items() if KEY.search(key)}
    if not weights:
        raise ValueError("No QKV adapter weights")
    cfg["target_modules"] = list(QKV)
    return cfg, weights, qkv_fingerprint(directory)


class SplitLoRARegistry:
    def __init__(self, models, sessions):
        self.models, self.sessions = models, sessions
        self.lock = RLock()

    @contextmanager
    def activate(self, model_id, adapter_id=None):
        with self.lock:
            model = self.models[model_id]
            if adapter_id is None:
                yield model, None
                return
            session = self.sessions[model_id, adapter_id]
            pending, handles = {}, []

            def apply_delta(layer, slot, widths):
                def hook(module, args, output):
                    if slot == 0:
                        if layer in pending:
                            raise RuntimeError("Previous QKV response was not consumed")
                        pending[layer] = session.exchange(layer, args[0], widths)
                    delta = pending[layer][slot]
                    if delta.shape != output.shape:
                        raise ValueError("LoRA delta shape differs from projection output")
                    if slot == 2:
                        del pending[layer]
                    return (output + delta.to(output.device)).to(output.dtype)
                return hook

            try:
                for layer, decoder in enumerate(model.model.layers):
                    projections = [getattr(decoder.self_attn, name) for name in QKV]
                    widths = tuple(module.out_features for module in projections)
                    for slot, module in enumerate(projections):
                        handles.append(module.register_forward_hook(
                            apply_delta(layer, slot, widths), prepend=True,
                        ))
                yield model, session.adapter_sha256
                if pending:
                    raise RuntimeError("Incomplete QKV projections")
            finally:
                for handle in handles:
                    handle.remove()

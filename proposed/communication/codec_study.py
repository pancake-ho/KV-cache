"""Evaluation arms and paired statistics for the HotpotQA codec study."""

from statistics import mean, median

from ..validation.e2e_workload import interval

# Method order is reversed on the second replay.
# Each entry identifies the request trace, stored KV codec, and mapper fit codec.
METHODS = {
    "full": ("full", None, None),
    "target_native_bf16": ("target_native", "raw", None),
    "target_native_bitpack5": ("target_native", "bitpack5", None),
    "cross_model_bf16": ("cross_model", "raw", "raw"),
    "cross_model_bitpack5": ("cross_model", "bitpack5", "raw"),
    "cross_model_bitpack5_refit": ("cross_model", "bitpack5", "bitpack5"),
    "cross_model_target_bitpack5": ("cross_model", "raw", "raw"),
}


def paired_metrics(replays, seed):
    pairs = (
        ("target_native_bitpack5", "target_native_bf16"),
        ("cross_model_bf16", "full"),
        ("cross_model_bitpack5", "cross_model_bf16"),
        ("cross_model_bitpack5_refit", "cross_model_bitpack5"),
        ("cross_model_bitpack5_refit", "full"),
        ("cross_model_target_bitpack5", "cross_model_bf16"),
        ("cross_model_target_bitpack5", "cross_model_bitpack5"),
    )
    values = {}
    for candidate, baseline in pairs:
        deltas = {"f1_points": [], "em_points": [], "ttft_ms": []}
        left = sorted(replays[candidate], key=lambda replay: replay["replay"])
        right = sorted(replays[baseline], key=lambda replay: replay["replay"])
        by_replay = []
        for trial, reference in zip(left, right, strict=True):
            if trial["replay"] != reference["replay"]:
                raise ValueError("Replay IDs differ across study arms")
            qa = [row for row in trial["requests"] if row["kind"] != "producer"]
            full = [row for row in reference["requests"] if row["kind"] != "producer"]
            by_replay.append(list(zip(qa, full, strict=True)))
        for pairs_by_question in zip(*by_replay, strict=True):
            ids = {(row["request_id"], row["token_sha256"], row["adapter_sha256"])
                   for pair in pairs_by_question for row in pair}
            if len(ids) != 1:
                raise ValueError("Paired QA inputs differ across study arms or replays")
            for metric, key, scale in (
                ("f1_points", "f1", 100), ("em_points", "exact_match", 100),
                ("ttft_ms", "ttft_ms", 1),
            ):
                deltas[metric].append(
                    scale * mean(row[key] - control[key] for row, control in pairs_by_question)
                )
        values[f"{candidate}_minus_{baseline}"] = {
            metric: {"mean": mean(samples), "question_bootstrap_ci95": interval({"qa": samples}, seed)}
            for metric, samples in deltas.items()
        }
    return values


def entry_bytes_p50(replays):
    sizes = [
        row["resident_kv_bytes"] - row["resident_kv_bytes_before"]
        + row["cache_policy_metrics"]["evicted_bytes"]
        for replay in replays
        for row in replay["requests"]
        if row["kind"] == "producer" and row["cache_policy_metrics"]["admission"] == "stored"
    ]
    return median(sizes) if sizes else None

class MappedTargetBitpack:
    def __init__(self, mapper, codec):
        self.mapper = mapper
        self.codec = codec

    def map_prefix(self, layers, prefix_ids, *, source_model, target_model):
        return self.mapper.map_prefix(
            layers, prefix_ids, source_model=source_model, target_model=target_model,
            transfer_prefix=self.round_trip,
        )

    def round_trip(self, mapped, positions):
        from transformers import DynamicCache

        packed = self.codec.encode(mapped.to_legacy_cache())
        decoded = self.codec.decode(packed)
        return DynamicCache.from_legacy_cache(decoded), positions

"""Inspect BF16 prefix equivalence and run controlled compressed repair comparisons."""

import json
from itertools import takewhile
from pathlib import Path
from random import Random
from statistics import mean

from ..validation.e2e_workload import distribution

REPAIR_FRACTIONS = {
    "cross_model_repair60": 0.60,
    "cross_model_repair80": 0.80,
    "cross_model_bf16_repair80": 0.80,
    "cross_model_repair100": 1.00,
}
BF16_REPAIR = "cross_model_bf16_repair80"


def before_eos(ids, eos):
    end = next((i for i, token in enumerate(ids) if token in eos), len(ids))
    return ids[:end]


def select_questions(pool, spec, eos, seed):
    reference = {}
    with Path(spec["reference_report"]).open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row.get("kind") == "replay" and row["replay"] == 0 and row["method"] in {
                "full", "target_native_bf16",
            }:
                reference[row["method"]] = {
                    item["question_id"]: item for item in row["requests"] if item["kind"] != "producer"
                }
    full, native = (reference[name] for name in ("full", "target_native_bf16"))
    hashes = {item[0]["question_id"]: item[0]["token_sha256"] for item in pool}
    if hashes.keys() != full.keys() or full.keys() != native.keys() or any(
        digest != full[key]["token_sha256"] or digest != native[key]["token_sha256"]
        for key, digest in hashes.items()
    ):
        raise ValueError("Diagnostic pool does not match job 225966 question IDs and prompt hashes")
    probes = {}
    for key, row in full.items():
        left, right = row["generated_ids"], native[key]["generated_ids"]
        if before_eos(left, eos) != before_eos(right, eos):
            probes[key] = tuple(a for a, _ in takewhile(lambda pair: pair[0] == pair[1], zip(left, right)))
    if not probes or not any(not history for history in probes.values()):
        raise ValueError("The reference report contains no usable native-prefill divergences")
    ordinary = [key for key in hashes if key not in probes]
    selected_ids = probes.keys() | set(Random(seed).sample(ordinary, spec["questions"] - len(probes)))
    return [item for item in pool if item[0]["question_id"] in selected_ids], probes


def build_traces(traces, probe_ids, *, warmup=False):
    full, native, cross = (traces[name] for name in ("full", "target_native", "cross_model"))
    sanity = cross if warmup else [event for event in cross if event.document["question_id"] in probe_ids]
    return {
        "full": full,
        "target_native_bf16": native,
        "cross_model_repair60": cross,
        "cross_model_repair80": cross,
        BF16_REPAIR: cross,
        "cross_model_repair100": sanity,
    }


def compare_logits(full_logits, split_logits):
    full_logits = full_logits[0, -1].float()
    split_logits = split_logits[0, -1].float()
    full_top, full_idx = full_logits.topk(2)
    split_top, split_idx = split_logits.topk(2)
    full_margin = (full_top[0] - full_top[1]).item()
    split_margin = (split_top[0] - split_top[1]).item()
    max_error = (full_logits - split_logits).abs().max().item()
    return {
        "logits_max_abs_diff": max_error,
        "full_argmax": int(full_logits.argmax().item()),
        "split_argmax": int(split_logits.argmax().item()),
        "full_top2_ids": full_idx.tolist(),
        "split_top2_ids": split_idx.tolist(),
        "full_top1_top2_margin": full_margin,
        "split_top1_top2_margin": split_margin,
        "argmax_stability_bound_holds": 2 * max_error < full_margin,
    }


def native_prefill_probe(runtime, event, history):
    request = event.request
    ids = request.token_ids
    boundary = event.document["source_prefix_tokens"]
    with runtime.adapters.activate(request.model_id, request.adapter_id) as (model, adapter_sha256):
        full = runtime.forward(model, ids, 0)
        full_layers = runtime.layers(model, full.past_key_values, len(ids))
        prefix = runtime.forward(model, ids[:boundary], 0)
        prefix_layers = runtime.layers(model, prefix.past_key_values, boundary)
        del prefix
        layer_errors = [
            {
                "layer": layer,
                "k_max_abs_diff": (a_k[:, :, :boundary].float() - b_k.float()).abs().max().item(),
                "v_max_abs_diff": (a_v[:, :, :boundary].float() - b_v.float()).abs().max().item(),
            }
            for layer, ((a_k, a_v), (b_k, b_v)) in enumerate(zip(full_layers, prefix_layers, strict=True))
        ]
        del full_layers
        split = runtime.forward(model, ids[boundary:], boundary, runtime.copy_cache(prefix_layers))
        del prefix_layers
        first = compare_logits(full.logits, split.logits)
        # Teacher-force the common history from job 225966 in both paths so that
        # the logits at the old divergence see identical previous output tokens.
        for offset, token in enumerate(history, start=len(ids)):
            full = runtime.forward(model, (token,), offset, full.past_key_values)
            split = runtime.forward(model, (token,), offset, split.past_key_values)
        divergence = compare_logits(full.logits, split.logits) if history else first
    return {
        "question_id": event.document["question_id"],
        "token_sha256": event.document["token_sha256"],
        "adapter_sha256": adapter_sha256,
        "prefix_tokens": boundary,
        "historical_divergence_step_1based": len(history) + 1,
        "first_token_logits": first,
        "historical_divergence_logits": divergence,
        "prefix_kv_by_layer": layer_errors,
    }


def generation_stats(replays, full_replays, eos):
    reference = {(replay["replay"], row["request_id"]): row
                 for replay in full_replays for row in replay["requests"]}
    pairs = [(row, reference[replay["replay"], row["request_id"]])
             for replay in replays for row in replay["requests"] if row["kind"] != "producer"]

    return {
        "qa_requests": len(pairs),
        "mean_generated_tokens": mean(len(row["generated_ids"]) for row, _ in pairs),
        "generated_tokens": distribution([len(row["generated_ids"]) for row, _ in pairs]),
        "eos_stops": sum(row["generated_ids"][-1] in eos for row, _ in pairs),
        "first_token_matches_full": sum(row["generated_ids"][0] == base["generated_ids"][0]
                                        for row, base in pairs),
        "pre_eos_token_matches_full": sum(before_eos(row["generated_ids"], eos)
                                         == before_eos(base["generated_ids"], eos) for row, base in pairs),
    }

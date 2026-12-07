"""Build a controlled HotpotQA trace for cache capacity and repeated reuse."""

from statistics import mean, median

from ..validation.e2e_workload import distribution
from ..validation.reuse_experiment.request_schedule import make_reuse_trace
from .system_comparison import SYSTEM_ARMS


def pressure_arms(spec):
    """Return method -> (storage/fit codec, cache budget in MiB)."""
    if arm := spec.get("system_arm"):
        return {arm: SYSTEM_ARMS[arm]}
    if spec.get("native_only"):
        return {"target_native_4096mib": ("bitpack5", 4096)}
    if spec.get("upload_reuse"):
        return {
            "full": (None, None),
            "cross_model_4096mib": ("bitpack5", 4096),
            "uploaded_cross_model_4096mib": ("bitpack5", 4096),
        }
    arms = {"full": (None, None)}
    for mib in spec["capacities_mib"]:
        if spec.get("compare_bf16"):
            arms[f"cross_model_bf16_{mib}mib"] = ("raw", mib)
        arms[f"cross_model_{mib}mib"] = ("bitpack5", mib)
    return arms


def make_pressure_trace(selected, tokenizer, pair, case, spec, seed):
    count = spec["requests_per_question"]
    profile = {
        "questions_per_document": count,
        "reuse_experiment": "pressure",
        "pressure_window": spec["pressure_window"],
    }
    # HotpotQA contributes one reference question per prefix. Replays of it
    # have distinct request IDs but retain the same question and token hashes.
    repeated = [item for item in selected for _ in range(count)]
    return make_reuse_trace(
        repeated, tokenizer, pair, {**case, "reuse_count": count}, profile, seed,
    )


def summarize_pressure(entry, replays, trace, capacity_mib):
    uploads = [item["source_upload"] for replay in replays for item in replay["requests"]
               if "source_upload" in item]
    if uploads:
        entry["source_upload"] = {
            "objects": len(uploads), "payload_bytes": sum(item["payload_bytes"] for item in uploads),
            **{key: distribution([item[key] for item in uploads]) for key in (
                "ud_prefill_ms", "ud_encode_ms", "es_receive_ms", "es_gpu_stage_ms", "payload_receive_mbps",
                "es_admit_ms", "source_ready_ms",
            )},
        }

    queries = [event for event in trace if event.kind != "producer"]
    targets = len(queries)
    entry.update(
        qa_documents=len({event.document["document_sha256"] for event in queries}),
        unique_questions=len({event.document["question_id"] for event in queries}),
        qa_requests_per_replay=targets,
        cache_capacity_mib=capacity_mib,
        effective_qa_per_second=median(targets / row["wall_seconds"] for row in replays),
        trace_wall_seconds=distribution([row["wall_seconds"] for row in replays]),
        producer_setup_ms=distribution([row["producer_setup_ms"] for row in replays]),
        lora_payload_bytes=round(mean(row["hidden_bytes"] + row["delta_bytes"] for row in replays)),
    )
    requests = [q for replay in replays for q in replay["requests"] if q["kind"] != "producer"]
    if capacity_mib is not None and "resident_entries_before" in requests[0]:
        entry["lookup"] = {
            "resident_entries_before": distribution([q["resident_entries_before"] for q in requests]),
            "peak_resident_entries": max(q["resident_entries"] for r in replays for q in r["requests"]),
            "semantic_candidates": distribution([q["semantic_candidates"] for q in requests]),
            "candidate_lookup_ms": distribution([q["candidate_lookup_ms"] for q in requests]),
            "semantic_encoding_ms": distribution([q["semantic_encoding_ms"] for q in requests]),
            "cluster_assignment_ms": distribution([q["cluster_assignment_ms"] for q in requests]),
            "total_lookup_ms": distribution([
                q["semantic_encoding_ms"] + q["cluster_assignment_ms"] + q["candidate_lookup_ms"]
                for q in requests
            ]),
        }
        entry["diagnostic_by_path"] = {}
        for path in sorted({q["path"] for q in requests}):
            rows = [q for q in requests if q["path"] == path]
            entry["diagnostic_by_path"][path] = {
                "requests": len(rows),
                **{key: distribution([q[key] for q in rows]) for key in (
                    "candidate_lookup_ms", "resident_entries_before", "semantic_candidates",
                    "ttft_ms", "application_ms",
                )},
                "f1": mean(q["f1"] for q in rows),
            }
    for path in ("cross_model_kv_hit", "native_kv_hit", "miss_recompute"):
        times = [request["ttft_ms"] for row in replays for request in row["requests"]
                 if request["kind"] != "producer" and request["path"] == path]
        if times:
            entry.setdefault("qa_ttft_by_path_ms", {})[path] = distribution(times)

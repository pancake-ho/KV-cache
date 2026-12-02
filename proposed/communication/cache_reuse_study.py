"""Build a controlled HotpotQA trace for cache capacity and repeated reuse."""

from statistics import mean, median

from ..validation.e2e_workload import distribution
from ..validation.reuse_experiment.request_schedule import make_reuse_trace


def capacities_by_method(capacities_mib):
    return {"full": None, **{f"cross_model_{mib}mib": mib for mib in capacities_mib}}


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
    for path in ("cross_model_kv_hit", "miss_recompute"):
        times = [request["ttft_ms"] for row in replays for request in row["requests"]
                 if request["kind"] != "producer" and request["path"] == path]
        if times:
            entry.setdefault("qa_ttft_by_path_ms", {})[path] = distribution(times)

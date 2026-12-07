"""Export one validated four-arm Slurm result as a poster-ready CSV."""

import argparse
import csv
import json
from pathlib import Path
import sys

from ..system_comparison import SYSTEM_ARMS, SYSTEM_REPAIR_FRACTIONS


def system_reports(root, job_id):
    reports = {}
    common = None
    for report in sorted(root.glob(f"ud_es_{job_id}_*/report.jsonl")):
        with report.open(encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                if row.get("kind") != "summary" or "system_comparison" not in row:
                    continue
                metadata = row["system_comparison"]
                arm = metadata["arm"]
                if arm not in SYSTEM_ARMS or arm in reports or set(row["methods"]) != {arm}:
                    raise ValueError(f"Invalid or duplicate comparison arm {arm} in {report}")
                entry = row["methods"][arm]
                memory = entry["device_gpu_memory"]
                if not memory["sample_count"] or memory["sampling_errors"]:
                    raise ValueError(f"Incomplete GPU sampling in {report}")
                current = {key: metadata[key] for key in (
                    "workload_sha256", "replays", "rpc_delay", "target_adapter_sha256",
                    "models", "questions", "requests_per_question",
                )}
                current["gpu_uuid"] = memory["gpu_uuid"]
                if common is not None and current != common:
                    raise ValueError(f"Workload or GPU differs in {report}")
                common = current
                questions = metadata["questions"]
                requests = questions * metadata["requests_per_question"]
                total = requests * metadata["replays"]
                expected_mib = SYSTEM_ARMS[arm][1]
                if (
                    entry["unique_questions"] != questions
                    or entry["qa_requests_per_replay"] != requests
                    or sum(entry["qa_paths"].values()) != total
                    or entry["cache_capacity_mib"] != expected_mib
                ):
                    raise ValueError(f"Incomplete workload in {report}")
                if arm in SYSTEM_REPAIR_FRACTIONS and (
                    entry.get("source_upload", {}).get("objects") != questions * metadata["replays"]
                    or metadata["upload_rate"] != "300mbit"
                    or metadata["repair_fraction"] != SYSTEM_REPAIR_FRACTIONS[arm]
                ):
                    raise ValueError(f"Incomplete or unexpected KV uplink in {report}")
                reports[arm] = entry, metadata, report
    if missing := SYSTEM_ARMS.keys() - reports.keys():
        raise ValueError(f"Missing comparison summaries: {', '.join(sorted(missing))}")
    return reports


def csv_rows(reports):
    gib = 1 << 30
    rows = []
    for arm in SYSTEM_ARMS:
        entry, metadata, report = reports[arm]
        rows.append({
            "method": arm,
            "questions": entry["unique_questions"],
            "requests_per_replay": entry["qa_requests_per_replay"],
            "replays": metadata["replays"],
            "cache_capacity_mib": entry["cache_capacity_mib"],
            "mapper_fit_route": metadata["mapper_fit_route"],
            "repair_fraction": metadata["repair_fraction"],
            "hit_rate_pct": round(100 * entry["qa_hit_rate"], 3),
            "ttft_mean_ms": round(entry["ttft_ms"]["mean"], 3),
            "ttft_p50_ms": round(entry["ttft_ms"]["p50"], 3),
            "ttft_p95_ms": round(entry["ttft_ms"]["p95"], 3),
            "response_p50_ms": round(entry["application_ms"]["p50"], 3),
            "response_p95_ms": round(entry["application_ms"]["p95"], 3),
            "trace_wall_p50_s": round(entry["trace_wall_seconds"]["p50"], 3),
            "source_setup_p50_s": round(entry["producer_setup_ms"]["p50"] / 1000, 3),
            "qa_per_second": round(entry["effective_qa_per_second"], 5),
            "gpu_used_sampled_peak_gib": round(entry["device_gpu_memory"]["peak_used_bytes_sampled"] / gib, 3),
            "es_torch_peak_allocated_gib": round(entry["peak_allocated_bytes"] / gib, 3),
            "es_torch_peak_reserved_gib": round(entry["peak_reserved_bytes"] / gib, 3),
            "peak_resident_kv_gib": round(entry["peak_resident_kv_bytes"] / gib, 3),
            "qa_f1_pct": round(100 * entry["qa_f1"], 3),
            "qa_em_pct": round(100 * entry["qa_em"], 3),
            "kv_upload_total_mib": round(entry.get("source_upload", {}).get("payload_bytes", 0) / (1 << 20), 3),
            "workload_sha256": metadata["workload_sha256"],
            "report": str(report),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", type=int)
    parser.add_argument("--root", type=Path, default=Path("results/e2e"))
    args = parser.parse_args()
    try:
        rows = csv_rows(system_reports(args.root, args.job_id))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()

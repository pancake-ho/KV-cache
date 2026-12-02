"""Capture the clocks visible to a Slurm worker outside timed replay."""

import os
from pathlib import Path
import subprocess


def clock_snapshot():
    cpu_mhz = {}
    allowed = os.sched_getaffinity(0)
    for index in sorted(allowed):
        frequency = Path(f"/sys/devices/system/cpu/cpu{index}/cpufreq/scaling_cur_freq")
        try:
            cpu_mhz[index] = int(frequency.read_text()) / 1000
        except (OSError, ValueError):
            continue
    columns = "uuid,name,clocks.current.sm,clocks.current.memory"
    try:
        gpu = subprocess.run(
            ["nvidia-smi", f"--query-gpu={columns}", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, timeout=10,
        )
        gpu_rows = gpu.stdout.strip().splitlines() if gpu.returncode == 0 else []
        error = gpu.stderr.strip() if gpu.returncode else None
    except (OSError, subprocess.TimeoutExpired) as exc:
        gpu_rows = []
        error = str(exc)
    return {
        "cpu_mhz_by_id": cpu_mhz, "cpu_affinity": sorted(allowed),
        "gpu_columns": columns.split(","), "gpu_rows": gpu_rows, "gpu_error": error,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }

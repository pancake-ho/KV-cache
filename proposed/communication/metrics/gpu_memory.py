"""Sample device-wide VRAM while the ES and any UD workers share a GPU."""

from contextlib import contextmanager
import os
import subprocess
from threading import Event, Thread


def query(kind, columns, *options):
    result = subprocess.run(
        ["nvidia-smi", f"--query-{kind}={columns}", "--format=csv,noheader,nounits", *options],
        text=True, capture_output=True, check=True, timeout=5,
    )
    return [tuple(cell.strip() for cell in line.split(",")) for line in result.stdout.splitlines()]


def process_gpu_uuid():
    matches = [uuid for pid, uuid in query("compute-apps", "pid,gpu_uuid") if pid == str(os.getpid())]
    if len(set(matches)) != 1:
        raise RuntimeError("Could not identify the serving worker's GPU for device-wide VRAM sampling")
    return matches[0]


def device_used_bytes(uuid):
    [(used_mib,)] = query("gpu", "memory.used", "-i", uuid)
    return int(used_mib) << 20


@contextmanager
def sample_device_memory(uuid, interval_seconds=0.25):
    state = {"peak_used_bytes": 0, "sample_count": 0}
    stop = Event()

    def sample():
        used = device_used_bytes(uuid)
        state["peak_used_bytes"] = max(state["peak_used_bytes"], used)
        state["sample_count"] += 1

    def poll():
        while not stop.wait(interval_seconds):
            try:
                sample()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                state["sampling_error"] = str(exc)
                break

    sample()
    thread = Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        stop.set()
        thread.join()

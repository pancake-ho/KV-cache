"""Orchestrate an isolated Source KV upload on the existing UD–ES veth."""

import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from . import config
from .launcher import namespace_command, snapshot_network
from .metrics.netem import finalize_network_report


def main():
    root = Path("results/e2e").resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"kv_uplink_{os.environ['SLURM_JOB_ID']}_", dir=root))
    print(f"Results {output}", flush=True)
    snapshot_network(output, "before")
    receiver = namespace_command(config.ES_NAMESPACE, "rx.kv_upload", output)
    sender = namespace_command(config.UD_NAMESPACE, "tx.kv_upload", output)
    with subprocess.Popen(receiver) as es:
        try:
            subprocess.run(sender, check=True)
            if es.wait(timeout=60) != 0:
                raise subprocess.CalledProcessError(es.returncode, receiver)
        finally:
            if es.poll() is None:
                es.terminate()
                try:
                    es.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    es.kill()
                    es.wait()
    snapshot_network(output, "after")
    finalize_network_report(output)

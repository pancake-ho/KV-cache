"""Run the configured experiment in the existing network namespaces."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from . import config
from .metrics.netem import finalize_network_report


def namespace_command(namespace, module, *args):
    return [
        *config.NAMESPACE_COMMAND, namespace, sys.executable, "-u", "-m",
        f"proposed.communication.{module}", *(str(arg) for arg in args),
    ]


def snapshot_network(output, phase):
    for side, namespace, local_ip, peer_ip in (
        ("es", config.ES_NAMESPACE, config.ES_IP, config.UD_IP),
        ("ud", config.UD_NAMESPACE, config.UD_IP, config.ES_IP),
    ):
        command = namespace_command(
            namespace, "metrics.netem", local_ip, peer_ip, output / side, phase,
        )
        subprocess.run(command, check=True)


def main():
    root = Path("results/e2e").resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"ud_es_{os.environ['SLURM_JOB_ID']}_", dir=root))
    print(f"Results {output}", flush=True)
    snapshot_network(output, "before")

    workers = []
    try:
        es = namespace_command(config.ES_NAMESPACE, "benchmark", output)
        workers.append(subprocess.Popen(es))
        for index, adapter in enumerate(config.ADAPTERS):
            ud = namespace_command(config.UD_NAMESPACE, "rx.lora_delta",
                                   adapter, config.PORT + index)
            workers.append(subprocess.Popen(ud, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}))
        if config.PAPER_UPLOAD_REUSE:
            sender = namespace_command(config.UD_NAMESPACE, "tx.kv_reuse")
            workers.append(subprocess.Popen(sender))
        if workers[0].wait():
            raise subprocess.CalledProcessError(workers[0].returncode, es)
        for worker in workers[1:]:
            if worker.wait(timeout=30):
                raise subprocess.CalledProcessError(worker.returncode, worker.args)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()

    snapshot_network(output, "after")
    finalize_network_report(output)


if __name__ == "__main__":
    main()

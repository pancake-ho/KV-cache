"""Settings for the single-node UD–ES TCP experiment."""

from getpass import getuser
from os import getenv
from pathlib import Path

DATASET = "hotpotqa"  # qasper or hotpotqa
HOTPOTQA_PATH = Path("/data") / getuser() / "kv_mapper_optim_runs/datasets/hotpot-dev-distractor.parquet"
HOTPOTQA_QUESTIONS = 8
HOTPOTQA_SKIP = 0

ES_NAMESPACE = "kv-es"
UD_NAMESPACE = "kv-ud"
ES_IP = "10.203.0.1"
UD_IP = "10.203.0.2"
VETH_PREFIX_LENGTH = 30
NETEM_DELAY = "2ms"
NETEM_RATE = "100mbit"
NAMESPACE_COMMAND = ("ip", "netns", "exec")
PORT = 38197
SOCKET_TIMEOUT = 300

PAIR = "1.7b-4b"
QA_JOB = "222976"
QA_REPORT = None
ADAPTERS = ("medqa_17b", "medqa")
CACHE_MIB = 512
REPAIR_FRACTION = 0.60
REPEATS = 2
MAPPER_ARTIFACT = Path(
    "/data/surt321/repos/lab/kv_cache/results/e2e/"
    "ud_es_225283_nf_hjtnd/lora_artifacts/medqa"
)  # Fit once in this job, or set the completed artifact directory.


# Select a fixed paper run per Slurm job, e.g. KV_TOP_ARCH_MAIN=quality:medqa:30.
# Jobs inherit this value in every ES/UD process.
MAIN_RUN = getenv("KV_TOP_ARCH_MAIN")
SOURCE_CODEC_DIAGNOSTIC = MAIN_RUN == "source-codec-225121"
if SOURCE_CODEC_DIAGNOSTIC:
    PAIR, ADAPTERS = "1.7b-4b", ("medqa_17b", "medqa")
    QA_JOB = "222976"
    REPAIR_FRACTION = 0.60
    REPEATS = 2
    NETEM_RATE = None
    if MAPPER_ARTIFACT is None:
        raise ValueError("Set MAPPER_ARTIFACT to the fitted Split-LoRA MedQA mapper")
elif MAIN_RUN is not None:
    parts = MAIN_RUN.split(":")
    if (len(parts) != 3 or parts[0] not in {"quality", "link"}
            or parts[1] not in {"medqa", "medmcqa", "fpb"} or parts[2] not in {"30", "60"}):
        raise ValueError("Expected KV_TOP_ARCH_MAIN={quality|link}:{medqa|medmcqa|fpb}:{30|60}")
    experiment, target, repair = parts
    if ADAPTERS != ("medqa_17b", target):
        MAPPER_ARTIFACT = None
    ADAPTERS = ("medqa_17b", target)
    DATASET = "hotpotqa"
    REPAIR_FRACTION = int(repair) / 100
    # The link run samples 20 prefix lengths from the same 100-question holdout.
    HOTPOTQA_SKIP = 8
    HOTPOTQA_QUESTIONS = 100 if experiment == "quality" else 20
    NETEM_RATE = None if experiment == "quality" else "100mbit"
    REPEATS = 1 if experiment == "quality" else 2

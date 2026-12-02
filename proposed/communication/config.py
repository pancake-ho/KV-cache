"""Settings for the single-node UD–ES TCP experiment."""

from getpass import getuser
from os import getenv
from pathlib import Path

from ..validation.config import MODEL_17B, MODEL_4B, MULTI_USER_ADAPTERS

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

# QKV-only MedQA checkpoints for the Top-Arch experiment.
MEDQA_QKV_ROOT = Path("/data") / getuser() / "models/lora_exp/phase3c_qwen3_qkv_medqa_seed2026"
MEDQA_QKV_ADAPTERS = ("medqa_qkv_17b", "medqa_qkv_4b")
ADAPTER_CHECKPOINTS = {
    **MULTI_USER_ADAPTERS,
    MEDQA_QKV_ADAPTERS[0]: (MODEL_17B, "medqa", MEDQA_QKV_ROOT / "job_225890/medqa/seed2026/adapter_final"),
    MEDQA_QKV_ADAPTERS[1]: (MODEL_4B, "medqa", MEDQA_QKV_ROOT / "job_225892/medqa/seed2026/adapter_final"),
}
MEDQA_QKV_MAPPER_ARTIFACT = None  # Set to this pair's artifact after fitting.

PAPER_CODEC_RUN = "paper-codec-study-hotpotqa"
PAPER_CACHE_REUSE_RUN = "paper-cache-reuse-hotpotqa"

# Select a fixed paper run per Slurm job, e.g. KV_TOP_ARCH_MAIN=quality:medqa:30.
# Jobs inherit this value in every ES/UD process.
MAIN_RUN = getenv("KV_TOP_ARCH_MAIN")
PAPER_CACHE_REUSE = MAIN_RUN == PAPER_CACHE_REUSE_RUN
SOURCE_CODEC_DIAGNOSTIC = MAIN_RUN == "source-codec-225121"
REPLAY_225121_QKV = MAIN_RUN in {"replay-225121-qkv", "replay-225121-qkv-expanded"}
REPLAY_225121_MAX_QUESTIONS = 32 if MAIN_RUN == "replay-225121-qkv-expanded" else None

if SOURCE_CODEC_DIAGNOSTIC:
    PAIR, ADAPTERS = "1.7b-4b", ("medqa_17b", "medqa")
    QA_JOB = "222976"
    REPAIR_FRACTION = 0.60
    REPEATS = 2
    NETEM_RATE = None
    if MAPPER_ARTIFACT is None:
        raise ValueError("Set MAPPER_ARTIFACT to the fitted Split-LoRA MedQA mapper")

elif REPLAY_225121_QKV:
    ADAPTERS = MEDQA_QKV_ADAPTERS
    MAPPER_ARTIFACT = Path(
        "/data/surt321/repos/lab/kv_cache/results/e2e/"
        "ud_es_225894_b0vn7mfo/lora_artifacts/medqa_qkv_4b"
    )
    REPAIR_FRACTION = 0.60
    REPEATS = 3
    NETEM_RATE = None
    REPLAY_225121_CODEC = getenv("KV_TOP_REPLAY_CODEC", "raw")
    if REPLAY_225121_CODEC not in {"raw", "bitpack5"}:
        raise ValueError("KV_TOP_REPLAY_CODEC must be raw or bitpack5")

elif MAIN_RUN not in {None, PAPER_CODEC_RUN, PAPER_CACHE_REUSE_RUN}:
    paper_adapters = {
        "medqa": ("medqa_17b", "medqa"),
        "medmcqa": ("medqa_17b", "medmcqa"),
        "fpb": ("medqa_17b", "fpb"),
        "medqa_qkv": MEDQA_QKV_ADAPTERS,
    }
    parts = MAIN_RUN.split(":")
    if (len(parts) != 3 or parts[0] not in {"quality", "link"}
            or parts[1] not in paper_adapters or parts[2] not in {"30", "60"}):
        raise ValueError("Expected KV_TOP_ARCH_MAIN={quality|link}:{medqa|medmcqa|fpb|medqa_qkv}:{30|60}")
    experiment, target, repair = parts
    artifacts = {ADAPTERS: MAPPER_ARTIFACT, MEDQA_QKV_ADAPTERS: MEDQA_QKV_MAPPER_ARTIFACT}
    ADAPTERS = paper_adapters[target]
    MAPPER_ARTIFACT = artifacts.get(ADAPTERS)
    DATASET = "hotpotqa"
    REPAIR_FRACTION = int(repair) / 100
    # The link run samples 20 prefix lengths from the same 100-question holdout.
    HOTPOTQA_SKIP = 8
    HOTPOTQA_QUESTIONS = 100 if experiment == "quality" else 20
    NETEM_RATE = None if experiment == "quality" else "100mbit"
    REPEATS = 1 if experiment == "quality" else 2

if PAPER_CACHE_REUSE:
    DATASET = "hotpotqa"
    HOTPOTQA_QUESTIONS = 256
    HOTPOTQA_SKIP = 108  # Extend the codec-study evaluation cohort.
    CACHE_REUSE_REQUESTS = 3
    CACHE_REUSE_WINDOW = 32
    CACHE_REUSE_CAPACITIES_MIB = (512, 4096)
    CACHE_REUSE_NEW_TOKENS = 32
    ADAPTERS = MEDQA_QKV_ADAPTERS
    MAPPER_ARTIFACT = Path("/data") / getuser() / (
        "repos/lab/kv_cache/results/e2e/ud_es_225966_l0ip3ow7/lora_artifacts/medqa_qkv_4b"
    )
    CACHE_MIB = CACHE_REUSE_CAPACITIES_MIB[0]
    REPAIR_FRACTION = 0.60
    REPEATS = 2
    NETEM_RATE = None

PAPER_CODEC_STUDY = MAIN_RUN == PAPER_CODEC_RUN
if PAPER_CODEC_STUDY:
    DATASET = "hotpotqa"
    HOTPOTQA_QUESTIONS = 200
    HOTPOTQA_SKIP = 108  # Earlier pilot 8 and 100-question run.
    PAPER_CODEC_NEW_TOKENS = 32
    ADAPTERS = MEDQA_QKV_ADAPTERS
    MAPPER_ARTIFACT = Path("/data") / getuser() / (
        "repos/lab/kv_cache/results/e2e/ud_es_225894_b0vn7mfo/lora_artifacts/medqa_qkv_4b"
    )
    CACHE_MIB = 512
    REPAIR_FRACTION = 0.60
    REPEATS = 2
    NETEM_RATE = None

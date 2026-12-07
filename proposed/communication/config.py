"""Settings for the single-node UD–ES TCP experiment."""

from getpass import getuser
from os import getenv
from pathlib import Path

from ..validation.config import MODEL_17B, MODEL_4B, MULTI_USER_ADAPTERS
from .system_comparison import SYSTEM_ARMS, SYSTEM_PROFILE, SYSTEM_REPAIR_FRACTIONS

DATASET = "hotpotqa"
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
KV_REUSE_PORT = PORT + 2
KV_REUSE_RATE = "100mbit"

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
PAPER_CAPACITY_RUN = "paper-cache-capacity-hotpotqa"
PAPER_QASPER_CAPACITY_RUN = "paper-cache-capacity-qasper"
PAPER_2WIKI_CAPACITY_RUN = "paper-cache-capacity-2wikimqa"
PAPER_2WIKI_UPLOAD_RUN = "paper-upload-reuse-2wikimqa"
PAPER_NATIVE_RUN = "paper-target-native-hotpotqa"
PAPER_UPLOAD_REUSE_RUN = "paper-upload-reuse-hotpotqa"
PAPER_QUALITY_DIAGNOSTIC_RUN = "paper-quality-diagnostic-hotpotqa"
PAPER_ARC_REPAIR_RUN = "paper-arc-challenge-repair"

# Select a fixed paper run per Slurm job, e.g. KV_TOP_ARCH_MAIN=quality:medqa:30.
# Jobs inherit this value in every ES/UD process.
MAIN_RUN = getenv("KV_TOP_ARCH_MAIN")
PAPER_SYSTEM_COMPARISON = MAIN_RUN == SYSTEM_PROFILE
SYSTEM_ARM = getenv("KV_POSTER_SYSTEM_ARM") if PAPER_SYSTEM_COMPARISON else None
if PAPER_SYSTEM_COMPARISON and SYSTEM_ARM not in SYSTEM_ARMS:
    raise ValueError("Use the system comparison Slurm entry point to select an arm")
PAPER_QASPER_CAPACITY = MAIN_RUN == PAPER_QASPER_CAPACITY_RUN
PAPER_2WIKI_CAPACITY = MAIN_RUN == PAPER_2WIKI_CAPACITY_RUN
PAPER_2WIKI_UPLOAD = MAIN_RUN == PAPER_2WIKI_UPLOAD_RUN
PAPER_2WIKI = PAPER_2WIKI_CAPACITY or PAPER_2WIKI_UPLOAD
PAPER_CAPACITY = PAPER_2WIKI_CAPACITY or MAIN_RUN in {PAPER_CAPACITY_RUN, PAPER_QASPER_CAPACITY_RUN}
PAPER_NATIVE = MAIN_RUN == PAPER_NATIVE_RUN
PAPER_UPLOAD_REUSE = (
    PAPER_2WIKI_UPLOAD or MAIN_RUN == PAPER_UPLOAD_REUSE_RUN or SYSTEM_ARM in SYSTEM_REPAIR_FRACTIONS
)
PAPER_CACHE_REUSE = PAPER_CAPACITY or MAIN_RUN in {
    PAPER_CACHE_REUSE_RUN, PAPER_NATIVE_RUN,
} or PAPER_UPLOAD_REUSE or PAPER_SYSTEM_COMPARISON
PAPER_QUALITY_DIAGNOSTIC = MAIN_RUN == PAPER_QUALITY_DIAGNOSTIC_RUN
PAPER_ARC_REPAIR = MAIN_RUN == PAPER_ARC_REPAIR_RUN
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

elif MAIN_RUN not in {None, PAPER_CODEC_RUN, PAPER_QUALITY_DIAGNOSTIC_RUN,
                      PAPER_ARC_REPAIR_RUN} and not PAPER_CACHE_REUSE:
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

if PAPER_CACHE_REUSE or PAPER_QUALITY_DIAGNOSTIC or PAPER_ARC_REPAIR:
    DATASET = "qasper" if PAPER_QASPER_CAPACITY else "hotpotqa"
    HOTPOTQA_SKIP = 108
    ADAPTERS = MEDQA_QKV_ADAPTERS
    MAPPER_ARTIFACT = Path("/data") / getuser() / (
        "repos/lab/kv_cache/results/e2e/ud_es_225966_l0ip3ow7/lora_artifacts/medqa_qkv_4b"
    )
    REPAIR_FRACTION = 0.60
    REPEATS = 2
    NETEM_RATE = None

if PAPER_CACHE_REUSE:
    # Job 226109 found 337 eligible items. After skip=108, use seven full windows.
    HOTPOTQA_QUESTIONS = 224
    CACHE_REUSE_REQUESTS = 3
    CACHE_REUSE_WINDOW = 32
    CACHE_REUSE_CAPACITIES_MIB = (512, 4096)
    CACHE_REUSE_NEW_TOKENS = 32
    CACHE_MIB = CACHE_REUSE_CAPACITIES_MIB[0]

if PAPER_CAPACITY:
    if PAPER_2WIKI_CAPACITY:
        REPEATS = 2
    elif PAPER_QASPER_CAPACITY:
        QASPER_DOCUMENTS = CACHE_REUSE_WINDOW
        CACHE_REUSE_CAPACITIES_MIB = (4096,)
        CACHE_MIB = CACHE_REUSE_CAPACITIES_MIB[0]
        REPEATS = 1
    else:
        HOTPOTQA_QUESTIONS = int(getenv("KV_CAPACITY_QUESTIONS", "64"))
        REPEATS = int(getenv("KV_CAPACITY_REPEATS", "1"))
        if HOTPOTQA_QUESTIONS not in (32, 64, 96) or REPEATS not in (1, 2):
            raise ValueError("Expected 32, 64, or 96 contexts and one or two replays")
    REPAIR_FRACTION = 0.80
    CAPACITY_BF16_ARTIFACT = Path("/data") / getuser() / (
        "repos/lab/kv_cache/results/e2e/"
        "ud_es_225894_b0vn7mfo/lora_artifacts/medqa_qkv_4b"
    )

if PAPER_NATIVE or PAPER_UPLOAD_REUSE:
    CACHE_REUSE_CAPACITIES_MIB = (4096,)
    REPEATS = 1
    REPAIR_FRACTION = 0.80
    HOTPOTQA_QUESTIONS = 64
    if PAPER_UPLOAD_REUSE:
        HOTPOTQA_QUESTIONS = 8
        CACHE_REUSE_REQUESTS = 2
        CACHE_REUSE_WINDOW = 8

if PAPER_SYSTEM_COMPARISON:
    HOTPOTQA_QUESTIONS = int(getenv("KV_POSTER_CONTEXTS", "64"))
    REPEATS = int(getenv("KV_POSTER_REPEATS", "2"))
    if HOTPOTQA_QUESTIONS not in {8, 64} or REPEATS not in {1, 2}:
        raise ValueError("System comparison expects 8 or 64 questions and one or two replays")
    CACHE_REUSE_WINDOW = min(32, HOTPOTQA_QUESTIONS)
    CACHE_REUSE_REQUESTS = 3
    CACHE_REUSE_CAPACITIES_MIB = (4096,)
    CACHE_MIB = 4096
    REPAIR_FRACTION = SYSTEM_REPAIR_FRACTIONS.get(SYSTEM_ARM, 0.0)
    KV_REUSE_RATE = "300mbit"
    CAPACITY_BF16_ARTIFACT = MEDQA_QKV_MAPPER_ARTIFACT or (
        Path("/data") / getuser() /
        "repos/lab/kv_cache/results/e2e/ud_es_225894_b0vn7mfo/lora_artifacts/medqa_qkv_4b"
    )

if PAPER_2WIKI:
    DATASET = "2wikimqa"
    LONG_BENCH_PREFIX_TOKENS = (1536, 4500)
    if PAPER_2WIKI_CAPACITY:
        LONG_BENCH_DOCUMENTS = int(getenv("KV_2WIKI_CONTEXTS", "72"))
        LONG_BENCH_MIN_DOCUMENTS = 24
        repair_percent = int(getenv("KV_2WIKI_REPAIR_PERCENT", "80"))
        if not 24 <= LONG_BENCH_DOCUMENTS <= 72 or repair_percent not in (50, 80):
            raise ValueError("2WikiMQA capacity requires 24–72 contexts and 50% or 80% repair")
        REPAIR_FRACTION = repair_percent / 100
        # Up to 4500 tokens per 1.7B context. A 24-entry bitpack5 window fits 4 GiB.
        CACHE_REUSE_WINDOW = 24
    else:
        LONG_BENCH_DOCUMENTS = LONG_BENCH_MIN_DOCUMENTS = CACHE_REUSE_WINDOW
        CACHE_REUSE_REQUESTS = int(getenv("KV_2WIKI_UPLOAD_REQUESTS") or CACHE_REUSE_REQUESTS)
        REPEATS = int(getenv("KV_2WIKI_UPLOAD_REPEATS") or REPEATS)
        if CACHE_REUSE_REQUESTS < 1 or REPEATS < 1:
            raise ValueError("2WikiMQA upload requires positive request and replay counts")
        KV_REUSE_RATE = getenv("KV_2WIKI_UPLOAD_RATE", KV_REUSE_RATE)
        if KV_REUSE_RATE not in {"50mbit", "100mbit", "300mbit"}:
            raise ValueError("KV_2WIKI_UPLOAD_RATE must be 50mbit, 100mbit, or 300mbit")

if PAPER_QUALITY_DIAGNOSTIC or PAPER_ARC_REPAIR:
    DIAGNOSTIC_BF16_ARTIFACT = Path("/data") / getuser() / (
        "repos/lab/kv_cache/results/e2e/ud_es_225894_b0vn7mfo/lora_artifacts/medqa_qkv_4b"
    )

if PAPER_QUALITY_DIAGNOSTIC:
    HOTPOTQA_QUESTIONS = 200  # Reconstruct the exact evaluation pool from job 225966.
    DIAGNOSTIC_QUESTIONS = 24
    DIAGNOSTIC_NEW_TOKENS = 32
    DIAGNOSTIC_REFERENCE_REPORT = MAPPER_ARTIFACT.parents[1] / "report.jsonl"

if PAPER_ARC_REPAIR:
    DATASET = "arc_challenge"
    ARC_CHALLENGE_PATH = HOTPOTQA_PATH.parent / "arc-challenge-test.parquet"
    ARC_QUESTIONS = 96
    ARC_NEW_TOKENS = 8
    ARC_REPAIR_FRACTIONS = (20, 30, 50, 80)
    ARC_BF16_REPAIR = 30
    # Each query immediately follows its producer. Keep resident entries below
    # the semantic index's candidate limit for both BF16 and bitpack5.
    CACHE_MIB = 32
    REPEATS = 1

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

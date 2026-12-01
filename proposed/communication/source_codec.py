"""Frozen LongBench prompt identities for the source KV codec comparison."""

# Prompt hash, cached prefix tokens, total prompt tokens from Slurm job 225121.
QUESTIONS = (
    ("0c6889e7ab893157a328ec59c4c9d8f1005594096b2c3c35dcbbcdf50c2bbf95", 2000, 2025),
    ("a194bbee1ec1520c2b77b8fb7c878f3fc0f91c9ec39f765b28f55fe3fa55a019", 3627, 3652),
    ("5250f9a8072e3d1ed2be167fe17035c7d3a72c25e053b36c9d0b6a353c5ecd4f", 1816, 1854),
    ("3e434c9b0286491984643a96a08b316a52f79b126399604a5d7ec973ddbe7f81", 2869, 2902),
    ("772622d1a34723c4ac3ae9059867a02565523bd3a74d19d7976423317d5ac937", 2020, 2046),
    ("5103921b5f796dd175853dc94b4a368acd898c77b6b743669caa2350f373da5f", 3015, 3043),
    ("33d32bd86736ecdcbdf5c0a609de4b47e97a99e8ab89761631cf865dbf57bbc2", 1674, 1696),
    ("6e57eded710006b816ddd8426d595ce0d40c38dead37b3a928d28129d7cb89c5", 2874, 2897),
)
QA_REPORT_SHA256 = "ce4dab79d86159f37008298a3a9a079ab81054bc1f6d8ba6341d832aa816a4d1"


def select_cohort(cohort, qa_report_sha256):
    """Recover the exact earlier QA inputs in their recorded order."""
    if qa_report_sha256 != QA_REPORT_SHA256:
        raise ValueError("Source codec comparison requires the QA report used by job 225121")
    by_prompt = {
        (row["token_sha256"], row["source_prefix_tokens"], row["prompt_tokens"]): row
        for row in cohort
    }
    if missing := [prompt[0] for prompt in QUESTIONS if prompt not in by_prompt]:
        raise ValueError(f"Missing frozen questions from job 225121: {', '.join(missing)}")
    return [by_prompt[prompt] for prompt in QUESTIONS]

"""Build a held-out ARC-Challenge cohort with direct choice-label scoring."""

from hashlib import sha256
from random import Random
import re

from ..e2e_inputs import check_tokenizers, sha

DATASET = "ai2_arc_challenge_test"
DATA_SHA256 = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
ANSWER_LETTERS = "ABCDE"


def render_prompt(context, template, tokenizers):
    marker = "__KV_ARC_PREFIX_BOUNDARY__"
    if marker in context:
        raise ValueError("ARC question contains the boundary marker")
    message = {"role": "user", "content": (
        f"{context}{marker}\n\nReply with just the letter of the correct answer."
    )}
    rendered = template.apply_chat_template([message], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
    prefix, suffix = rendered.split(marker)
    text = prefix + suffix
    options = {"add_special_tokens": False, "return_attention_mask": False, "verbose": False}
    encoding = template(text, return_offsets_mapping=True, **options)
    ids = encoding["input_ids"]
    boundary = next((i for i, (_, end) in enumerate(encoding["offset_mapping"])
                     if end > len(prefix)), len(ids))
    if not 0 < boundary < len(ids) or any(tokenizer(text, **options)["input_ids"] != ids
                                          for tokenizer in tokenizers):
        raise ValueError("ARC prompt boundary or tokenizer IDs differ")
    return ids, boundary


def format_question(row):
    texts = row["choices"]["text"]
    labels = row["choices"]["label"]
    if (not 2 <= len(texts) <= len(ANSWER_LETTERS) or len(texts) != len(labels)
            or len(set(labels)) != len(labels) or row["answerKey"] not in labels):
        raise ValueError(f"Invalid choice labels for ARC item {row['id']}")
    options = "\n".join(f"{letter}. {option.strip()}"
                        for letter, option in zip(ANSWER_LETTERS[:len(texts)], texts, strict=True))
    context = f"Question: {row['question'].strip()}\nChoices:\n{options}"
    return context, ANSWER_LETTERS[labels.index(row["answerKey"])]


def score_choice(text, references):
    match = re.match(r"\s*([A-E])\s*(?:[.)](?=\s|$)|$)", text, flags=re.IGNORECASE)
    choice = match[1].upper() if match else None
    correct = int(choice in references)
    # Keep the common trace schema. ARC summaries expose exact_match as accuracy.
    return {"predicted_choice": choice, "correct_choice": references[0],
            "f1": float(correct), "exact_match": correct}


def load_arc_cohort(spec, reference, count, template, tokenizers, seed):
    from pyarrow.parquet import read_table

    from ...src.exp.mapper_optim.inputs import token_hash
    from .qasper_cohort import calibration_shingles, shingles, words

    if sha(spec["path"]) != DATA_SHA256:
        raise ValueError("ARC-Challenge test Parquet fingerprint differs")
    check_tokenizers(template, tokenizers)
    excluded = calibration_shingles(reference)
    rows = read_table(spec["path"], columns=["id", "question", "choices", "answerKey"]).to_pylist()
    rows.sort(key=lambda row: row["id"])
    Random(seed).shuffle(rows)
    cohort, prompts, seen = [], [], set()
    for row in rows:
        context, answer = format_question(row)
        if any(part in excluded for part in shingles(words(context))):
            continue
        ids, boundary = render_prompt(context, template, tokenizers)
        prefix_hash = token_hash(ids[:boundary])
        if prefix_hash in seen:
            continue
        seen.add(prefix_hash)
        digest = sha256(context.encode()).hexdigest()
        cohort.append({"dataset": DATASET, "group": DATASET, "question_id": row["id"],
                       "paper_id": digest, "document_sha256": digest, "token_sha256": token_hash(ids),
                       "prompt_tokens": len(ids), "source_prefix_tokens": boundary, "answers": [answer]})
        prompts.append((ids, boundary))
        if len(cohort) == count:
            return cohort, prompts
    raise ValueError(f"Found {len(cohort)} distinct ARC-Challenge prompts; need {count}")

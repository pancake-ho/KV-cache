"""Select held-out, untruncated questions from the pinned LongBench archive."""

from hashlib import sha256
from random import Random

from ...src.exp.mapper_optim.inputs import token_hash
from ..e2e_inputs import check_tokenizers, longbench_rows, render_qa_prompt
from .qasper_cohort import calibration_shingles, shingles, words


def load_longbench_cohort(spec, reference, profile, template, tokenizers, seed):
    check_tokenizers(template, tokenizers)
    dataset = spec["dataset"]
    excluded = calibration_shingles(reference)
    rows = list(longbench_rows(reference["dataset"], {dataset})[dataset].items())
    Random(seed).shuffle(rows)
    minimum, maximum = profile["prefix_tokens"]
    limit = profile["documents"]
    required = spec["minimum_documents"]
    if not 1 <= required <= limit or not 0 < minimum <= maximum:
        raise ValueError("Invalid LongBench cohort limits")

    cohort, prompts, seen = [], [], set()
    for line, row in rows:
        context, question = row["context"].strip(), row["input"].strip()
        answers = list(dict.fromkeys(answer.strip() for answer in row["answers"] if answer.strip()))
        if not context or not question or not answers:
            continue
        terms = words(context)
        canonical = sha256(" ".join(terms).encode()).digest()
        if canonical in seen or any(part in excluded for part in shingles(terms)):
            continue
        tokens, boundary = render_qa_prompt(context, question, template, tokenizers)
        if not minimum <= boundary <= maximum:
            continue
        seen.add(canonical)
        digest = sha256(context.encode()).hexdigest()
        cohort.append({
            "dataset": dataset, "group": dataset, "line": line, "paper_id": digest,
            "question_id": f"{dataset}:{line}", "document_sha256": digest,
            "token_sha256": token_hash(tokens), "prompt_tokens": len(tokens),
            "source_prefix_tokens": boundary, "answers": answers,
        })
        prompts.append((tokens, boundary))
        if len(cohort) == limit:
            break
    if len(cohort) < required:
        raise ValueError(f"{dataset} has {len(cohort)} eligible contexts; need at least {required}")
    return cohort, prompts

"""Build a fixed HotpotQA diagnostic cohort without truncating its evidence."""

from hashlib import sha256
from random import Random

from ...src.exp.mapper_optim.inputs import token_hash
from ..e2e_inputs import check_tokenizers, render_qa_prompt, sha
from .qasper_cohort import calibration_shingles, shingles, words

DATASET = "hotpotqa_distractor_validation"
DATA_SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"


def load_hotpotqa_cohort(spec, reference, profile, template, tokenizers, seed):
    from pyarrow.parquet import read_table

    path = spec["path"]
    if sha(path) != spec["sha256"]:
        raise ValueError(f"HotpotQA distractor validation fingerprint differs at {path}")
    check_tokenizers(template, tokenizers)
    excluded = calibration_shingles(reference)
    rows = read_table(path, columns=["id", "question", "answer", "context", "supporting_facts"]).to_pylist()
    Random(seed).shuffle(rows)
    minimum, maximum = profile["prefix_tokens"]
    skip = spec.get("skip", 0)
    if type(skip) is not int or skip < 0:
        raise ValueError("HotpotQA skip must be a nonnegative integer")
    count = profile["documents"]
    pool_size = spec.get("pool_size", count)
    if type(pool_size) is not int or not 1 <= count <= pool_size:
        raise ValueError("HotpotQA pool_size must cover the requested cohort")
    cohort, prompts, seen = [], [], set()
    for row in rows:
        question, answer = row["question"].strip(), row["answer"].strip()
        if not question or not answer:
            continue
        data = row["context"]
        passages = list(zip(data["title"], data["sentences"], strict=True))
        by_title = dict(passages)
        facts = row["supporting_facts"]
        supports = list(zip(facts["title"], facts["sent_id"], strict=True))
        if len(set(facts["title"])) < 2 or not all(
            title in by_title and 0 <= index < len(by_title[title]) and by_title[title][index].strip()
            for title, index in supports
        ):
            continue
        context = "\n\n".join(f"[{title}]\n{''.join(sentences)}" for title, sentences in passages)
        digest = sha256(context.encode()).hexdigest()
        if digest in seen or any(part in excluded for part in shingles(words(context))):
            continue
        tokens, boundary = render_qa_prompt(context, question, template, tokenizers)
        if not minimum <= boundary <= maximum:
            continue
        seen.add(digest)
        if len(seen) <= skip:
            continue
        cohort.append({
            "dataset": DATASET, "group": DATASET, "paper_id": digest, "question_id": row["id"],
            "document_sha256": digest, "token_sha256": token_hash(tokens),
            "prompt_tokens": len(tokens), "source_prefix_tokens": boundary, "answers": [answer],
        })
        prompts.append((tokens, boundary))
        if len(cohort) == pool_size:
            if count == pool_size:
                return cohort, prompts
            by_length = sorted(range(pool_size), key=lambda i: cohort[i]["source_prefix_tokens"])
            indices = sorted(by_length[(2 * i + 1) * pool_size // (2 * count)] for i in range(count))
            return [cohort[i] for i in indices], [prompts[i] for i in indices]
    raise ValueError(f"Found {len(seen)} eligible HotpotQA questions; need {skip + pool_size}, including pilot skip")

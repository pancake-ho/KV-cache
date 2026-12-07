"""Treatments and exact-token lookup for the end-to-end poster experiment."""

from collections import defaultdict
from hashlib import sha256
import json


SYSTEM_PROFILE = "paper-system-compare-hotpotqa"
SYSTEM_ARMS = {
    "full": (None, None),
    "cachebridge": ("raw", 4096),
    "rarecache": ("raw", 4096),
    "proposed": ("bitpack5", 4096),
}

SYSTEM_REPAIR_FRACTIONS = {"cachebridge": 0.0, "rarecache": 0.8, "proposed": 0.8}


def workload_fingerprint(trace):
    targets = [
        (event.request.request_id, event.document["question_id"], event.document["token_sha256"])
        for event in trace if event.kind != "producer"
    ]
    return sha256(json.dumps(targets, separators=(",", ":")).encode()).hexdigest()


class ExactPrefixIndex:
    """Find cached prefixes by token IDs, without a semantic encoder."""

    def __init__(self):
        self.prefixes = defaultdict(dict)
        self.keys = {}

    @staticmethod
    def assign(text):
        return {"cluster_id": 0, "semantic_encoding_ms": 0.0, "cluster_assignment_ms": 0.0}

    def add(self, key, metadata):
        tokens = tuple(metadata["token_ids"])
        bucket = self.prefixes[len(tokens)].setdefault(tokens, {})
        bucket[key] = metadata
        self.keys[key] = tokens

    def invalidate(self, key):
        tokens = self.keys.pop(key)
        group = self.prefixes[len(tokens)]
        bucket = group[tokens]
        del bucket[key]
        if not bucket:
            del group[tokens]
        if not group:
            del self.prefixes[len(tokens)]

    def discover(self, cluster_id, token_ids):
        tokens = tuple(token_ids)
        return [
            {"metadata": metadata}
            for length in sorted(self.prefixes, reverse=True)
            if length < len(tokens)
            for metadata in self.prefixes[length].get(tokens[:length], {}).values()
        ]

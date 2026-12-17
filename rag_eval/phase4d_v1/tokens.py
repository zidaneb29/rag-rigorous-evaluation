"""Offline ordinary-token encoding. Never invoke tiktoken's remote cache loader."""
from base64 import b64decode
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys
import json

import tiktoken

ENCODING = "o200k_base"
SHA = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
MARGIN = 128


@lru_cache(maxsize=1)
def encoder():
    data = (Path(sys.prefix)/"o200k_base.tiktoken").read_bytes()
    if sha256(data).hexdigest() != SHA:
        raise ValueError("Unverified vocabulary")
    ranks = {b64decode(key): int(n) for key,n in (line.split() for line in data.splitlines())}
    # o200k_base pretokenization from OpenAI tiktoken 0.12.0, MIT.
    upper = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
    lower = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
    head = r"[^\r\n\p{L}\p{N}]?"
    tail = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    pattern = "|".join([head+upper+"*"+lower+"+"+tail, head+upper+"+"+lower+"*"+tail,
                        r"\p{N}{1,3}",r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
                        r"\s*[\r\n]+",r"\s+(?!\S)",r"\s+"])
    return tiktoken.Encoding(ENCODING, pat_str=pattern, mergeable_ranks=ranks, special_tokens={})


def measure(wire, empty):
    # 0.12.0 knows gpt-5 but its prefix table predates dot-version snapshots.
    if wire["model"] != "gpt-5.4-mini-2026-03-17" or tiktoken.encoding_name_for_model("gpt-5") != ENCODING:
        raise ValueError("Unexpected model encoding")
    def count(value):
        return len(encoder().encode_ordinary(value))
    def serialized(value):
        return json.dumps(value,ensure_ascii=False,separators=(",",":"))
    local = count(serialized(wire))
    evidence = count(wire["messages"][1]["content"])-count(empty["messages"][1]["content"])
    return dict(encoding=ENCODING, tokenizer=tiktoken.__version__, local_tokens=local,
                evidence_tokens=evidence, estimate=local+MARGIN)


def check_limits(total, evidence, completion):
    if not (0 < total <= 2048 and 0 <= evidence <= 1250 and 0 < completion <= 1024):
        raise ValueError("Request token limits")

"""Provisional capacity only. Never return members or adopt a fallback."""
from collections import Counter, defaultdict
from hashlib import sha256
from .sampling import _assign


def partition(ids, historical, exposed, duplicates, size=100):
    blocked = set(historical) | set(exposed)
    for item in duplicates:
        blocked.update(item["papers"])
    order = sorted(set(ids)-blocked,
                   key=lambda p: (sha256(("4404|expand|"+p).encode()).digest(), p))
    if not 0 < size <= len(order):
        raise ValueError("Insufficient reserve")
    return order[:-size], order[-size:]


def screen(base, active, forbidden, fetch):
    rows = list(base)
    if (len(set(active)) != len(active) or set(active) & forbidden
            or {p for _,p,_ in rows} & (forbidden | set(active))):
        raise ValueError("Paper overlap")

    def capacity(tier):
        if len({q for q,_,_ in rows}) != len(rows):
            raise ValueError("Duplicate question")
        rows.sort(key=lambda r: (sha256(("4404|"+r[0]).encode()).digest(), r[0]))
        return len(_assign(rows, tier))

    for pid in active:
        if capacity("A") == 15:
            return {"A":15}
        extra = fetch(pid)
        if any(p != pid or c not in range(7) for _,p,c in extra):
            raise ValueError("Unexpected paper or stratum")
        rows.extend(extra)
    exact = capacity("A")
    return {"A":exact} if exact == 15 else dict(A=exact,B=capacity("B"),C=capacity("C"))


def reference(gold, chunks):
    """Phase 4 reference rule. Supply original body slices without heading prefixes."""
    if gold.status != "eligible":
        return gold.status, []
    counts = Counter(a["answer_type"] for a in gold.annotations
                     if a["answer_type"] in ("extractive","free_form","yes_no"))
    kind = min(counts, key=lambda k: (-counts[k], k), default=gold.status)
    groups = defaultdict(list)
    for chunk in chunks:
        groups[chunk.paragraph_id].append(chunk)
    if any(not groups[p] for group in gold.sets for p in group):
        raise ValueError("Incomplete mapping")
    choices = [[c for p in sorted(group) for c in groups[p]] for group in gold.sets]
    return kind, min(choices, key=lambda g: (len(g),sum(len(c.text) for c in g),
                                            tuple(c.id for c in g)))

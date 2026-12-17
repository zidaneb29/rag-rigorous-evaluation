"""Inputs include externally verified approvals, manifest and billing attestations."""
from .metrics import score

STAGES = {"D1": (4, 2, 4), "D2": (6, 2, 4), "D3": (12, 3, 8)}


def decide(stage, rows, *, prior, authorized, design, operational, projected_usd):
    pos, neg, floor = STAGES[stage]
    order = tuple(STAGES)
    if (prior != order[:order.index(stage)] or authorized is not True or design is not True
            or operational is not True or not 0 <= projected_usd <= 10 or len(rows) != pos+neg):
        return "blocked"
    try:
        m = score(rows)
    except (ValueError, TypeError, AttributeError):
        return "blocked"
    s = m["contexts"][True, "S"]
    if (m["contexts"][False, "I"] != neg or sum(c.positive for c, _ in rows) != pos
            or s < floor or m["qualities"]["unjudgeable"]):
        return "blocked"
    if (m["failed"] or m["counts"]["conflicts"] or m["G"] < floor or 5*m["G"] < 4*s
            or m["appropriate"] != 1 or m["support"] != 1 or m["precision"] != 1
            or max(c.seconds for c, _ in rows) > 120
            or sum(c.seconds for c, _ in rows)*500 > 21600*len(rows)):
        return "fail"
    return "pass"

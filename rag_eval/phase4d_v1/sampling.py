"""Metadata only. Cells 0..5 are type × hit/miss, 6 is native negative.
Supply canonical paper groups and all excluded aliases after duplicate screening.
"""
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True)
class Match:
    tier: str | None
    questions: tuple
    capacity: tuple
    papers: int
    matched: tuple
    shortfall: int


def _assign(data, tier):
    # Unit augmentations in a residual network. Shared paper nodes cap exposure.
    flow = {}

    def edge(a, b, cap=1):
        flow.setdefault(a, {})[b] = cap
        flow.setdefault(b, {})[a] = 0

    for i in range(15):
        edge("start", i)
        for q, p, cell in data:
            eligible = cell == (i // 2 if i < 12 else 6) if tier == "A" else (cell == 6) == (i >= 12)
            if eligible:
                edge(i, ("q", q))
    for q, p, _ in data:
        edge(("q", q), ("p", p))
        edge(("p", p), "end", 2 if tier == "C" else 1)
    while True:
        parent = {"start": None}
        queue = deque(["start"])
        while queue and "end" not in parent:
            u = queue.popleft()
            for v, cap in flow[u].items():
                if cap and v not in parent:
                    parent[v] = u
                    queue.append(v)
        if "end" not in parent:
            break
        v = "end"
        while v != "start":
            u = parent[v]
            flow[u][v] -= 1
            flow[v][u] += 1
            v = u
    return tuple(node[1] for i in range(15) for node, cap in flow[i].items()
                 if node != "start" and cap == 0)


def match(rows, *, excluded, complete):
    """Rows are (question ID, paper ID, duplicate fingerprint, cell)."""
    if complete is not True or not isinstance(excluded, (set, frozenset)):
        raise ValueError("Incomplete exposure ledger")
    seen, papers, fingerprints = set(), {}, {}
    data = []
    for q, p, f, cell in rows:
        if (not all(isinstance(x, str) and x.strip() for x in (q, p, f))
                or q in seen or type(cell) is not int or cell not in range(7)
                or papers.setdefault(p, f) != f or fingerprints.setdefault(f, p) != p):
            raise ValueError("Invalid metadata or uncollapsed paper aliases")
        seen.add(q)
        if p not in excluded and f not in excluded:
            data.append((q, p, cell))
    data.sort(key=lambda r: (sha256(("4404|" + r[0]).encode()).digest(), r[0]))
    counts = Counter(r[2] for r in data)
    capacity = tuple(counts[i] for i in range(7))
    available = len({r[1] for r in data})
    matched = []
    for tier in "ABC":
        selected = _assign(data, tier)
        matched.append(len(selected))
        if len(selected) == 15:
            return Match(tier, selected, capacity, available, tuple(matched), 0)
    return Match(None, (), capacity, available, tuple(matched), 15-max(matched))

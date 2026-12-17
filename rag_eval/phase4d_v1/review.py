"""Join one named reviewer's complete batch to immutable response identities."""
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal
from pydantic import Field

from .contracts import Strict
from .status import Outcome, classify

Support = Literal["supported", "contradicted", "unsupported", "uncertain"]
Link = Literal["supporting", "joint", "contradicted", "unsupported", "invalid", "uncertain"]


class Case(Strict):
    id: str = Field(min_length=1)
    positive: bool
    context: Literal["S", "I", "U"]
    units: tuple[tuple[str, ...], ...]
    outcome: Outcome
    seconds: float = Field(ge=0)


class Annotation(Strict):
    index: int
    atoms: tuple[tuple[int, int, Support], ...]
    links: tuple[tuple[int, str, Link], ...]

    @property
    def support(self):
        if not self.atoms:
            return "uncertain"
        labels = {a[2] for a in self.atoms}
        return next(x for x in ("contradicted", "unsupported", "uncertain", "supported")
                    if x in labels)


class Label(Strict):
    id: str
    digest: str
    reviewer: str
    quality: Literal["correct", "partial", "incorrect", "unjudgeable", "failed", "abstained"]
    matched: tuple[str, ...]
    conflict: bool
    claims: tuple[Annotation, ...]


def check_case(case):
    result = case.outcome
    parsed = result.parsed
    http, finish, complete, choices, refusal, error = result.terminal
    if (not case.id.strip() or type(result.completed) is not bool
            or type(complete) is not bool or type(choices) is not int or type(refusal) is not bool
            or not isinstance(parsed.raw, str) or type(parsed.valid) is not bool
            or not isinstance(result.reason, str)
            or len(set(result.visible)) != len(result.visible)
            or any(not i.strip() for i in result.visible)
            or result != classify(parsed.raw,result.visible,http=http,finish=finish,
                                  complete=complete,choices=choices,refusal=refusal,error=error)):
        raise ValueError("Invalid response reconstruction")
    if result.kind == "failed":
        if not result.reason.strip():
            raise ValueError("Missing failure reason")
    elif not result.completed or result.reason or not parsed.valid or result.kind != parsed.state:
        raise ValueError("Outcome inconsistent with parsed response")
    if any(not unit.strip() for group in case.units for unit in group):
        raise ValueError("Blank information unit")


def validate(case, label):
    check_case(case)
    result = case.outcome
    parsed = result.parsed
    if label.id != case.id or not label.reviewer.strip() or label.digest != sha256(parsed.raw.encode()).hexdigest():
        raise ValueError("Reviewer or response identity")
    expected = {"failed": "failed", "abstain": "abstained"}.get(result.kind)
    if (expected and label.quality != expected) or (
            not expected and label.quality in ("failed", "abstained")):
        raise ValueError("Quality conflicts with status")
    if any(not u or len(set(u)) != len(u) for u in case.units):
        raise ValueError("Invalid unit key")
    hits = set(label.matched)
    if expected and hits:
        raise ValueError("Failed responses and abstentions cannot earn units")
    if label.conflict and not parsed.claims:
        raise ValueError("Conflict requires a claim")
    if len(hits) != len(label.matched) or not hits <= set().union(*case.units):
        raise ValueError("Unknown or repeated unit")
    if label.quality == "correct" and not any(set(u) <= hits for u in case.units):
        raise ValueError("Incomplete correct answer")
    if label.quality == "partial" and (not hits or any(set(u) <= hits for u in case.units)):
        raise ValueError("Inconsistent partial answer")
    if len(label.claims) != len(parsed.claims):
        raise ValueError("Claim coverage")
    for i, (a, c) in enumerate(zip(label.claims, parsed.claims)):
        if a.index != i or len(a.links) != len(c.citations):
            raise ValueError("Incorrect claim or link count")
        if len({(x,y) for x,y,_ in a.atoms}) != len(a.atoms):
            raise ValueError("Repeated proposition span")
        if bool(c.text.strip()) != bool(a.atoms) or any(
                not 0 <= start < end <= len(c.text) for start, end, _ in a.atoms):
            raise ValueError("Bad proposition span")
        seen = {}
        for j, (index, cid, tag) in enumerate(a.links):
            if (index != j or cid != c.citations[j] or seen.setdefault(cid, tag) != tag
                    or (cid in parsed.display[i]) == (tag == "invalid")):
                raise ValueError("Invalid link alignment")
        if list(seen.values()).count("joint") == 1:
            raise ValueError("A joint set needs at least two different members")


@dataclass(frozen=True)
class Batch:
    expected: frozenset[str]
    rows: tuple[tuple[Case, Label], ...]

    def __getitem__(self, index):
        return self.rows[index]

    def __len__(self):
        return len(self.rows)


def join(cases, labels):
    cases = [Case.model_validate(dict(c) if isinstance(c, Case) else c) for c in cases]
    labels = [Label.model_validate(l.model_dump() if isinstance(l, Label) else l) for l in labels]
    by_id = {l.id: l for l in labels}
    if (len(by_id) != len(labels) or len(cases) != len(labels)
            or {c.id for c in cases} != set(by_id) or len({l.reviewer for l in labels}) > 1):
        raise ValueError("Missing, duplicate, extra or mixed review records")
    rows = [(c, by_id[c.id]) for c in cases]
    for case, label in rows:
        validate(case, label)
    return Batch(frozenset(by_id), tuple(rows))

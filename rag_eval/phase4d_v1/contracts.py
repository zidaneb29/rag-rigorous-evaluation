"""Preserve raw assertions even when display filtering removes links."""
import json
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class Claim(Strict):
    text: str
    citations: list[str]


class Answer(Strict):
    state: Literal["answer"]
    claims: list[Claim] = Field(min_length=1, max_length=2)


class Abstain(Strict):
    state: Literal["abstain"]


class Envelope(Strict):
    result: Answer | Abstain = Field(discriminator="state")


@dataclass(frozen=True)
class Assertion:
    text: str
    citations: tuple[str, ...]


@dataclass(frozen=True)
class Parsed:
    raw: str
    state: str
    claims: tuple[Assertion, ...]
    display: tuple[tuple[str, ...], ...]
    valid: bool


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def parse(raw: str, visible: tuple[str, ...]) -> Parsed:
    claims = ()
    state = "invalid"
    try:
        data = json.loads(raw, object_pairs_hook=unique)
        result = data.get("result") if isinstance(data, dict) else None
        if isinstance(result, dict) and isinstance(result.get("claims"), list):
            claims = tuple(Assertion(c["text"], tuple(c["citations"]))
                           for c in result["claims"] if isinstance(c, dict)
                           and isinstance(c.get("text"), str)
                           and isinstance(c.get("citations"), list)
                           and all(isinstance(i, str) for i in c["citations"]))
        state = Envelope.model_validate(data).result.state
    except (ValueError, TypeError, RecursionError):
        pass
    display = tuple(tuple(dict.fromkeys(i for i in c.citations if i and i in visible))
                    for c in claims)
    valid = state != "invalid" and all(
        c.text.strip() and 1 <= len(c.citations) <= 5 and c.citations == ids
        for c, ids in zip(claims, display))
    return Parsed(raw, state, claims, display, valid)

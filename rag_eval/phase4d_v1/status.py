"""Normalized terminal metadata supplied by an offline caller."""
from dataclasses import dataclass
from .contracts import Parsed, parse


@dataclass(frozen=True)
class Outcome:
    kind: str
    reason: str
    parsed: Parsed
    visible: tuple[str, ...]
    completed: bool
    terminal: tuple[int | None, str | None, bool, int, bool, str | None]


def classify(raw, visible, *, http, finish, complete, choices, refusal=False, error=None):
    parsed = parse(raw, visible)
    reason = error or ""
    if not reason:
        if http != 200 or choices != 1 or complete is not True:
            reason = "incomplete_or_transport"
        elif refusal is not False:
            reason = "refusal"
        elif finish != "stop":
            reason = "nonterminal_or_filtered"
        elif not parsed.valid:
            reason = "contract"
    completed = http == 200 and complete is True and choices == 1 and finish == "stop" and not error
    return Outcome("failed" if reason else parsed.state, reason, parsed, tuple(visible), completed,
                   (http, finish, complete, choices, refusal, error))

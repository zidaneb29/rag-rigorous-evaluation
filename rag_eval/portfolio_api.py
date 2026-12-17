"""Explicit local requests only. Shared accounting, no historical stage releases."""
import getpass
import json
import sys
from time import monotonic
from statistics import median
import warnings

from . import portfolio_eval
from .phase4d_v1 import adapter, amendment, budget
from .phase4d_v1.contracts import unique
from .phase4d_v1.x29_route import supervise
from .phase4d_v1.x29_storage import seal, open_event

SMOKE = "d29d755229ba9b5c5ad74fbec52c3558b744883045cd6a84c677e389e6a72ce7"
# Set by the explicit local launcher only. No interactive calls by default.
APPROVED = {}
PAPER_ORDER = ("bert", "sbert", "dpr")


def read_key(prompt="One paid request. Restricted key (blank cancels): "):
    if not sys.stdin or not sys.stdin.isatty():
        raise ValueError("A local interactive terminal is required.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass(prompt)


def check(db, name, mode, *, batch=False):
    cap = 6 if batch and mode == "fixed" else APPROVED.get(mode, 0)
    stage = "portfolio-" + mode
    if (type(cap) is not int or cap <= 0 or amendment.smoke_digest(db) != SMOKE
            or db.execute("SELECT 1 FROM stages WHERE stage!='smoke'").fetchone()
            or db.execute("""SELECT 1 FROM attempts WHERE id=? OR state NOT IN ('estimated','settled')
                           OR stage NOT IN ('smoke','portfolio-demo','portfolio-fixed','portfolio-ragas')""", (name,)).fetchone()
            or db.execute("SELECT count(*) FROM attempts WHERE stage='portfolio-ragas'").fetchone()[0] not in (0,15)
            or db.execute("SELECT count(*) FROM attempts WHERE stage=?", (stage,)).fetchone()[0] >= cap
            or db.execute("SELECT count(*) FROM attempts WHERE stage!='smoke'").fetchone()[0] >= 29
            or budget.Ledger.used(db) + budget.micros(budget.FULL) > budget.LIMIT):
        raise ValueError("No available approval, duplicate request or outstanding reservation.")


def generate(question, result, *, validation_key=None):
    return _send(question=question, result=result, validation_key=validation_key)


def generate_fixed(number):
    if type(number) is not int or not 1 <= number <= 6:
        raise ValueError("Select a synthetic case from 1 to 6.")
    return _send(number=number)


def run_six():
    """One owner-authorized synthetic batch. Never restart or skip earlier attempts."""
    cases = portfolio_eval.fixed_cases()
    names = {"portfolio-" + adapter.request_digest(c["question"], tuple(p["text"] for p in c["visible"]))
             for c in cases}
    if (len(names) != 6 or len(cases) != 6 or adapter.configuration() != amendment.CONFIG
            or budget.micros(budget.FULL) != 6144 or open_event(seal("check")) != "check"):
        raise ValueError("Batch configuration mismatch.")
    book = budget.Ledger(amendment.CAMPAIGN, amendment.ORIGIN, amendment.CONFIG)
    with book.transaction() as db:
        check(db, next(iter(names)), "fixed", batch=True)
        if (db.execute("SELECT 1 FROM attempts WHERE stage!='smoke'").fetchone()
                or book.used(db) + 36864 > budget.LIMIT):
            raise ValueError("Previous attempt or insufficient headroom.")
    key = read_key("Six synthetic requests, max $0.036864. Restricted key (blank cancels): ")
    if not key or any(c.isspace() for c in key):
        raise ValueError("Cancelled before reservation.")
    try:
        for number in range(1, 7):
            result = _send(number=number, batch_key=key)
            print(f"{number}/6  {result['state']}  {result['seconds']:.2f}s  USD {result['cost']}", flush=True)
    finally:
        del key
    return fixed_summary()


def fixed_summary():
    book = budget.Ledger(amendment.CAMPAIGN, amendment.ORIGIN, amendment.CONFIG)
    with book.transaction() as db:
        rows = db.execute("""SELECT metadata, usd FROM attempts LEFT JOIN provenance USING(id)
                             LEFT JOIN estimates USING(id) WHERE stage='portfolio-fixed'
                             ORDER BY attempts.rowid""").fetchall()
    if any(raw is None for raw, _ in rows):
        raise ValueError("Pending request. Reconcile before reporting.")
    records = [json.loads(raw) for raw, _ in rows]
    report = portfolio_eval.summary([r["metrics"] for r in records])
    elapsed = [r["seconds"] for r in records]
    report.update(tokens=sum(r["usage"]["total"] or 0 for r in records),
                  estimated_usd=str(sum(budget.Decimal(cost) for _,cost in rows if cost is not None)),
                  missing_estimates=sum(cost is None for _,cost in rows),
                  latency_seconds=elapsed, median_seconds=median(elapsed) if elapsed else None,
                  spot_checks={r["case"]:open_event(r["spot"]) for r in records if "spot" in r})
    return report


def _send(*, question=None, result=None, number=None, batch_key=None, validation_key=None):
    mode = "fixed" if number is not None else "demo"
    batch = batch_key is not None and mode == "fixed" and type(number) is int and 1 <= number <= 6
    if (not batch and not APPROVED.get(mode)) or adapter.configuration() != amendment.CONFIG:
        raise ValueError("No release for this purpose.")
    if mode == "fixed":
        case = portfolio_eval.fixed_cases()[number - 1]
        question = case["question"]
        passages = tuple(p["text"] for p in case["visible"])
    else:
        from . import portfolio
        # Snapshot before checking. Only these exact strings are serialized.
        snapshot = dict(result, passages=[dict(r) for r in result["passages"]])
        if not portfolio.eligible(snapshot):
            raise ValueError("This material is local only.")
        passages = tuple(r["text"] for r in snapshot["passages"])
        question = question.strip()
        if validation_key is not None:
            pid = snapshot["paper_id"]
            if (pid not in PAPER_ORDER or question != portfolio.PAPERS[pid].questions[0]
                    or snapshot["method"] != "dense" or len(passages) != 3):
                raise ValueError("Unexpected smoke input.")
    if not 1 <= len(question) <= 1000:
        raise ValueError("Generation disabled or invalid input.")
    counts = adapter.counts(question, passages)
    adapter.check_limits(counts["estimate"], counts["evidence_tokens"], 1024)
    wire = adapter._wire(question, passages)
    name = "portfolio-" + budget.digest(wire)
    book = budget.Ledger(amendment.CAMPAIGN, amendment.ORIGIN, amendment.CONFIG)
    with book.transaction() as db:
        check(db, name, mode, batch=batch)
    key = batch_key if batch else (read_key() if validation_key is None else validation_key)
    if not key or any(c.isspace() for c in key):
        raise ValueError("Cancelled before reservation.")
    with book.transaction() as db:
        check(db, name, mode, batch=batch)
        if validation_key is not None:
            used = db.execute("SELECT count(*) FROM attempts WHERE stage='portfolio-demo'").fetchone()[0]
            if mode != "demo" or used != PAPER_ORDER.index(pid):
                raise ValueError("Unexpected paper order or prior attempt.")
        if batch and db.execute("SELECT count(*) FROM attempts WHERE stage!='smoke'").fetchone()[0] != number-1:
            raise ValueError("Out-of-order batch.")
        db.execute("""INSERT INTO attempts(id,stage,inputs,outputs,reserved,state)
                      VALUES(?,?,?,1024,?,'pending')""",
                   (name, "portfolio-" + mode, counts["estimate"], budget.micros(budget.FULL)))
    outcome, meta, cost, valid, seconds, usage = _request(wire, passages, key)
    del key
    record = dict(seconds=seconds, usage=usage, model=adapter.MODEL, returned=meta.get("returned"),
                  service_tier=meta.get("service_tier"),
                  request_id=meta.get("request_id"), valid=valid)
    if mode == "fixed":
        record["case"] = number
        raw = outcome.parsed.raw if outcome is not None else ""
        record["metrics"] = portfolio_eval.measure(case, raw, completed=valid)
        if valid and number <= 3:
            record["spot"] = seal(json.loads(raw)["result"])
    elif validation_key is not None:
        record.update(paper=pid, method=snapshot["method"], retrieval_ms=snapshot["request_ms"],
                      query_ms=snapshot["query_ms"], chunks=[r["chunk_id"] for r in snapshot["passages"]])
        if valid:
            record["spot"] = seal(json.loads(outcome.parsed.raw)["result"])
    with book.transaction() as db:
        if db.execute("UPDATE attempts SET state=? WHERE id=? AND state='pending'",
                      ("estimated" if valid else "unknown", name)).rowcount != 1:
            raise ValueError("Reservation needs review.")
        db.execute("INSERT INTO provenance VALUES(?,?)", (name, json.dumps(record)))
        if valid:
            db.execute("INSERT INTO estimates VALUES(?,?,?)", (name, str(cost), "portfolio"))
    if not valid:
        raise ValueError("Request failed. Reservation retained. Check accounting before continuing.")
    return _response(outcome, usage, seconds, cost)


def _request(wire, passages, key):
    start = monotonic()
    cost = None
    meta = {}
    outcome = None
    valid = False
    try:
        status, rid, data = supervise(None, wire, 120, key)
        if status != 200:
            raise ValueError
        visible = tuple(f"P{i+1}" for i in range(len(passages)))
        outcome, meta = adapter.normalize(json.loads(data, object_pairs_hook=unique), rid, visible)
        cost = budget.estimate(meta)
        valid = outcome.kind != "failed" and cost is not None and cost <= budget.FULL
    except Exception:
        # Never surface provider bodies or connection exceptions to the browser.
        valid = False
    finally:
        del key
    seconds = monotonic() - start
    valid = valid and 0 <= seconds < 120
    usage = {field: meta.get(field) for field in ("prompt", "output", "cached", "reasoning", "total")}
    return outcome, meta, cost, valid, seconds, usage


def _response(outcome, usage, seconds, cost):
    return dict(state=outcome.kind, claims=[dict(text=c.text, citations=list(c.citations))
                for c in outcome.parsed.claims], usage=usage, seconds=seconds, cost=str(cost))

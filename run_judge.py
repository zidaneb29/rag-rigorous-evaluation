"""One-shot owner run on the retained five answers. No automatic resume."""
import asyncio
import json
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_eval import portfolio_api as api
from rag_eval.phase4d_v1 import adapter, amendment, budget
from rag_eval.phase4d_v1.contracts import unique

LABELS = ("fixed-1", "fixed-2", "bert", "sbert", "dpr")
STAGE = "portfolio-ragas"


def check(db, index):
    counts = dict(db.execute("SELECT stage,count(*) FROM attempts GROUP BY stage"))
    if (not 0 <= index < 15 or counts.pop(STAGE, 0) != index
            or counts != {"smoke": 3, "portfolio-fixed": 6, "portfolio-demo": 3}
            or amendment.smoke_digest(db) != api.SMOKE
            or db.execute("SELECT 1 FROM stages WHERE stage!='smoke'").fetchone()
            or db.execute("SELECT 1 FROM attempts WHERE state NOT IN ('estimated','settled')").fetchone()
            or budget.micros(budget.FULL) != 6144
            or budget.Ledger.used(db) + (15-index)*6144 > budget.LIMIT):
        raise ValueError("Campaign unavailable or already attempted")


def send(book, key, index, wire):
    name = "ragas-" + budget.digest(wire)
    from rag_eval.phase4d_v1.tokens import encoder, MARGIN
    count = len(encoder().encode_ordinary(json.dumps(wire, ensure_ascii=False))) + MARGIN
    adapter.check_limits(count, 0, wire["max_completion_tokens"])
    with book.transaction() as db:
        check(db, index)
        db.execute("INSERT INTO attempts(id,stage,inputs,outputs,reserved,state) VALUES(?,?,?,1024,6144,'pending')",
                   (name, STAGE, count))
    start = monotonic()
    record = dict(label=LABELS[index//3], step=index%3, model=adapter.MODEL, valid=False)
    try:
        status, rid, raw = api.supervise(None, wire, 120, key)
        body = json.loads(raw, object_pairs_hook=unique)
        outcome, meta = adapter.normalize(body, rid, ())
        cost = budget.estimate(meta)
        record.update(request_id=rid, returned=meta.get("returned"), service_tier=meta.get("service_tier"),
                      usage={k: meta.get(k) for k in ("prompt","output","cached","reasoning","total")})
        # The generation contract differs. Reuse only envelope validation.
        if (status != 200 or not outcome.completed or meta.get("refusal") is not False
                or cost is None or cost > budget.FULL):
            raise ValueError
        result = json.loads(body["choices"][0]["message"]["content"], object_pairs_hook=unique)
        record["spot"] = api.seal(result)
        record["valid"] = True
    except Exception:
        pass
    record["seconds"] = monotonic()-start
    valid = record["valid"] = record["valid"] and record["seconds"] < 120
    with book.transaction() as db:
        if db.execute("UPDATE attempts SET state=? WHERE id=? AND state='pending'",
                      ("estimated" if valid else "unknown", name)).rowcount != 1:
            raise ValueError
        db.execute("INSERT INTO provenance VALUES(?,?)", (name, json.dumps(record)))
        if valid:
            db.execute("INSERT INTO estimates VALUES(?,?,?)", (name, str(cost), "portfolio"))
    if not valid:
        raise ValueError("Interrupted")
    return result


async def run():
    from rag_eval import ragas_eval as ev
    if adapter.configuration() != amendment.CONFIG or api.open_event(api.seal("ok")) != "ok":
        raise ValueError
    book = budget.Ledger(amendment.CAMPAIGN, amendment.ORIGIN, amendment.CONFIG)
    with book.transaction() as db:
        check(db, 0)
    rows = [c for c in ev.historical() if c.status == "answer"]
    if tuple(c.label for c in rows) != LABELS:
        raise ValueError
    embeddings = ev.LocalQueries()
    key = api.read_key("15 judge calls maximum, USD 0.092160. Restricted key (blank cancels): ")
    if not key or any(c.isspace() for c in key):
        return
    try:
        for i, case in enumerate(rows):
            def dispatch(wire):
                return send(book, key, i*3+len(judge.estimates)-1, wire)
            judge = ev.Judge(dispatch)
            scores = await ev.model_metrics(case, judge, embeddings)
            with book.transaction() as db:
                ident = db.execute("SELECT id FROM attempts WHERE stage=? ORDER BY rowid DESC LIMIT 1",
                                   (STAGE,)).fetchone()[0]
                value = json.dumps(scores)
                db.execute("INSERT INTO events(id,kind,value,checksum) VALUES(?,?,?,?)",
                           (ident, "ragas_scores", value, budget.digest(scores)))
            print(case.label, scores, flush=True)
    finally:
        del key


if __name__ == "__main__":
    try:
        asyncio.run(run())
    except (Exception, KeyboardInterrupt):
        raise SystemExit("Stopped. Do not retry. Check the private ledger.") from None

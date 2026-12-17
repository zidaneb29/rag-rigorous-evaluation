"""Local Streamlit entry point. No paid calls without a limit and a per-request terminal key."""
import argparse
from importlib.util import find_spec
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def configure_live(limit):
    from rag_eval import portfolio_api as api
    from rag_eval.phase4d_v1 import adapter, amendment, budget

    if type(limit) is not int or not 1 <= limit <= 29 or adapter.configuration() != amendment.CONFIG:
        raise ValueError("Invalid cumulative request limit or provider configuration.")
    adapter.counts("Check local tokenizer", ("Synthetic example",))
    book = budget.Ledger(amendment.CAMPAIGN, amendment.ORIGIN, amendment.CONFIG)
    with book.transaction() as db:
        used, total = db.execute("""SELECT count(CASE WHEN stage='portfolio-demo' THEN 1 END), count(*)
                                    FROM attempts WHERE stage!='smoke'""").fetchone()
        remaining = limit - used
        if (remaining <= 0 or total + remaining > 29
                or book.used(db) + remaining * budget.micros(budget.FULL) > budget.LIMIT):
            raise ValueError("Requested limit already reached or exceeds the shared campaign.")
        api.APPROVED["demo"] = limit
        try:
            api.check(db, "preflight", "demo")
        except Exception:
            api.APPROVED.pop("demo", None)
            raise
    print(f"Live mode · {remaining} interactive requests available · up to USD {remaining * budget.FULL}")


def validate_papers():
    """Run the app's paper search and provider path once per curated source."""
    from rag_eval import portfolio, portfolio_api as api
    configure_live(3)
    book = api.budget.Ledger(api.amendment.CAMPAIGN, api.amendment.ORIGIN, api.amendment.CONFIG)
    with book.transaction() as db:
        if db.execute("SELECT 1 FROM attempts WHERE stage='portfolio-demo'").fetchone():
            raise ValueError("Interactive attempt already recorded.")
    requests = []
    for pid in api.PAPER_ORDER:
        question = portfolio.PAPERS[pid].questions[0]
        result = portfolio.DemoExplorer(ROOT, pid).search(question, pid, "dense", 3)
        if not portfolio.eligible(result) or "0" not in {p["chunk_id"] for p in result["passages"]}:
            raise ValueError("Expected source unavailable.")
        counts = api.adapter.counts(question, tuple(p["text"] for p in result["passages"]))
        api.adapter.check_limits(counts["estimate"], counts["evidence_tokens"], 1024)
        requests.append((question, result))
        print(f"{pid} | {question} | retrieval {result['request_ms']:.1f} ms", flush=True)
    if api.open_event(api.seal("check")) != "check":
        raise ValueError("Private response storage unavailable.")
    key = api.read_key("Three paper requests. Restricted key (blank cancels): ")
    if not key or any(c.isspace() for c in key):
        raise ValueError("Cancelled before dispatch.")
    try:
        for question, result in requests:
            response = api.generate(question, result, validation_key=key)
            print(result["paper_id"], ascii(response), flush=True)
    finally:
        del key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--public-live", type=int, choices=range(1, 11), help="Personal requests per process")
    mode.add_argument("--live-limit", type=int, help="Owner-approved cumulative interactive call cap")
    mode.add_argument("--validate-papers", action="store_true", help="One live BGE request per ACL paper")
    mode.add_argument("--database", choices=("init", "ingest", "compare"), help="Local pgvector maintenance")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    # Local checkout has separate Python 3.12 UI and provider environments.
    if find_spec("streamlit") is None and sys.version_info[:2] == (3, 12):
        sys.path.append(str(ROOT / "artifacts/phase7a/venv/Lib/site-packages"))
    if find_spec("psycopg") is None and sys.version_info[:2] == (3, 12):
        sys.path.append(str(ROOT / "artifacts/pgdeps"))
    if args.database:
        from rag_eval.pg_store import manage
        manage(args.database)
        return
    if args.validate_papers:
        try:
            validate_papers()
        except (Exception, KeyboardInterrupt):
            raise SystemExit("Stopped. Do not retry. Inspect the ledger before continuing.") from None
        return
    if args.public_live is not None:
        from rag_eval import public_live
        public_live.enable(args.public_live)
    from streamlit.web import cli
    if args.live_limit is not None:
        configure_live(args.live_limit)
    sys.argv = ["streamlit", "run", str(ROOT / "streamlit_app.py"), "--server.address=127.0.0.1",
                "--server.headless=true", "--browser.gatherUsageStats=false", "--server.fileWatcherType=none"]
    cli.main()


if __name__ == "__main__":
    main()

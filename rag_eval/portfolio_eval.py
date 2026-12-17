"""Private fixed-context checks. With no arguments, only validate the six existing inputs."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
from statistics import mean

from .phase4d_v1 import adapter
from .phase4d_v1.contracts import parse

PLAN = Path(__file__).resolve().parents[2] / "rag-rigorous-evaluation-planning"


def fixed_cases():
    # Reuse the existing local Windows reader, with no review UI or write operation.
    reader = PLAN / "phase4d-review-ui-v01/review.py"
    audit = PLAN / "phase4d-review-audit-20261215/evidence.json.dpapi"
    allow = PLAN / "phase4d-key-review-v01/D1-allowlist.json.dpapi"
    for path, expected in (
        (reader, "63e0697242ad6e06d2de9f8221118367970392d1dc72a4824e5a70d89988d896"),
        (audit, "a079e8dfee5764f4e23bb6f81eac6614764118934217a4bf9134df3d39e6f566"),
        (allow, "f8e243996dcf6d458914a1d0d3bf2e3515378e6751955cec06a75f99083c365b"),
    ):
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Private input changed")
    spec = importlib.util.spec_from_file_location("private_review", reader)
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    labels = {row["id"]: row["reviewHistory"][-1] for row in review.read(audit)["rows"]
              if row["stage"] == "D1"}
    keys = {k["id"]: k for k in review.read(allow.parent / "review-queue.json.dpapi") if k["id"] in labels}
    ordered = review.read(allow)
    if len(keys) != 6 or len(ordered) != 6 or set(keys) != {i for i, _ in ordered}:
        raise ValueError("Incomplete synthetic cases")
    cases = []
    for i, expected in ordered:
        key, final = keys[i], labels[i]
        passages = tuple(p["text"] for p in key["visible"])
        if (review.digest(key) != final["proposalHash"] or final["decision"] != "APPROVE"
                or final["action"] != "Accept" or final["context"] != key["context"]
                or adapter.request_digest(key["question"], passages) != expected):
            raise ValueError("Synthetic binding mismatch")
        counts = adapter.counts(key["question"], passages)
        adapter.check_limits(counts["estimate"], counts["evidence_tokens"], 1024)
        cases.append(key)
    return cases


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def measure(case, raw, *, completed=True):
    visible = tuple(p["id"] for p in case["visible"])
    parsed = parse(raw, visible)
    ids = [pid for claim in parsed.claims for pid in claim.citations]
    valid = completed and parsed.valid
    answered = valid and parsed.state == "answer"
    sufficient = case["context"] == "S"
    match, f1 = False, 0.0
    if answered and sufficient:
        words = tokens(" ".join(c.text for c in parsed.claims))
        for group in case["complete_sets"]:
            target = tokens(" ".join(group))
            overlap = sum((Counter(words) & Counter(target)).values())
            f1 = max(f1, 2 * overlap / max(1, len(target) + len(words)))
            match |= bool(target) and words == target
    return dict(context=case["context"], valid=valid, answered=answered,
                abstained=valid and parsed.state == "abstain",
                links=len(ids), valid_links=sum(pid in visible for pid in ids),
                duplicates=sum(len(c.citations)-len(set(c.citations)) for c in parsed.claims),
                match=match if sufficient else None, f1=f1 if sufficient else None)


def summary(rows):
    sufficient = [r for r in rows if r["context"] == "S"]
    insufficient = [r for r in rows if r["context"] == "I"]

    def fraction(group, field):
        return [sum(row[field] for row in group), len(group)]

    return dict(valid=fraction(rows,"valid"), valid_links=[sum(r["valid_links"] for r in rows),
                sum(r["links"] for r in rows)], duplicates=sum(r["duplicates"] for r in rows),
                sufficient_answered=fraction(sufficient,"answered"),
                false_abstentions=fraction(sufficient,"abstained"),
                abstention_on_insufficient=fraction(insufficient,"abstained"),
                normalized_match=fraction(sufficient,"match"),
                mean_token_f1=mean(r["f1"] for r in sufficient) if sufficient else None,
                unresolved=sum(r["context"] == "U" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", type=int, choices=range(1,7), help="One authorized fixed request")
    mode.add_argument("--summary", action="store_true", help="Show existing metrics only")
    mode.add_argument("--run-six", action="store_true", help="Run the six authorized synthetic cases once")
    args = parser.parse_args()
    cases = fixed_cases()
    print("Fixed synthetic contexts", len(cases), dict(Counter(k["context"] for k in cases)))
    if args.summary or args.run_six:
        from .portfolio_api import fixed_summary, run_six
        try:
            report = run_six() if args.run_six else fixed_summary()
        except (Exception, KeyboardInterrupt):
            raise SystemExit("Stopped. Do not retry. Check the campaign ledger before continuing.") from None
        checks = report.pop("spot_checks")
        print(json.dumps(report, indent=2))
        for number, response in checks.items():
            case = cases[number - 1]
            print(f"Spot check {number}", json.dumps(dict(question=case["question"],
                  evidence=case["visible"], response=response), indent=2))
        return
    if not args.case:
        return
    from .portfolio_api import generate_fixed
    key = cases[args.case - 1]
    response = generate_fixed(args.case)
    result = {"state": response["state"]}
    if result["state"] == "answer":
        result["claims"] = response["claims"]
    row = measure(key, json.dumps(dict(result=result)))
    print(json.dumps(dict(case=args.case, metrics=row, seconds=response["seconds"],
                          usage=response["usage"], cost=response["cost"])))
    if args.case in (1, 2, 3):
        print("Local spot check", ascii([key["question"], key["visible"], key["complete_sets"], result]))


if __name__ == "__main__":
    main()

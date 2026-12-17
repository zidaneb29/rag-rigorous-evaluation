"""Optional local Ragas analysis. No network transport or provider credentials."""
import argparse
import asyncio
from contextlib import closing
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sqlite3

os.environ.update(RAGAS_DO_NOT_TRACK="true", HF_HUB_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", LANGCHAIN_TRACING_V2="false",
                  LANGSMITH_TRACING="false")
from ragas import SingleTurnSample
from ragas.metrics import IDBasedContextPrecision
from ragas.metrics.collections import Faithfulness, AnswerRelevancy
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.embeddings.base import BaseRagasEmbedding

from .papers import PAPERS
from .portfolio_eval import fixed_cases, measure
from .phase4d_v1 import adapter, budget, tokens
from .phase4d_v1.contracts import parse, unique
from .phase4d_v1.x29_storage import open_event


@dataclass(frozen=True)
class Case:
    label: str
    question: str
    contexts: tuple
    ids: tuple
    status: str
    answer: str = ""


def restore(name, stage, state, record, fixed):
    ids = ()
    if stage == "portfolio-fixed" and type(record.get("case")) is int and 1 <= record["case"] <= 6:
        key = fixed[record["case"] - 1]
        label = f"fixed-{record['case']}"
        question = key["question"]
        contexts = tuple(p["text"] for p in key["visible"])
    elif stage == "portfolio-demo" and record.get("paper") in ("bert", "sbert", "dpr"):
        label = record["paper"]
        paper = PAPERS[label]
        ids = tuple(record["chunks"])
        if (record["method"] != "dense" or len(ids) != 3 or len(set(ids)) != 3
                or not set(ids) <= set(map(str, range(len(paper.sections))))):
            raise ValueError("Unexpected retrieval")
        question = paper.questions[0]
        contexts = tuple(paper.sections[int(i)][1] for i in ids)
    else:
        raise ValueError("Outside the existing diagnostics")
    if name != "portfolio-" + adapter.request_digest(question, contexts):
        raise ValueError("Question or passage mismatch")

    def row(status, answer=""):
        return Case(label, question, contexts, ids, status, answer)

    if (state not in ("estimated", "settled") or record.get("valid") is not True
            or record.get("returned") != adapter.MODEL or record.get("model") != adapter.MODEL
            or record.get("service_tier") != "default"):
        return row("failed or unverified")
    if "spot" not in record:
        if not ids and record["metrics"].get("abstained") is True:
            return row("abstention (metrics only)")
        return row("text unavailable")
    raw = json.dumps({"result": open_event(record["spot"])})
    result = parse(raw, tuple(f"P{i+1}" for i in range(len(contexts))))
    if not result.valid:
        return row("malformed or invalid citation")
    if not ids and measure(key, raw) != record["metrics"]:
        raise ValueError("Stored metric mismatch")
    if result.state == "abstain":
        return row("abstention")
    return row("answer", " ".join(c.text for c in result.claims))


def historical():
    fixed = fixed_cases()
    with closing(sqlite3.connect(budget.CANONICAL.as_uri() + "?mode=ro", uri=True)) as db:
        rows = [restore(name, stage, state, json.loads(raw, object_pairs_hook=unique), fixed)
                for name, stage, state, raw in db.execute("""
                SELECT id,stage,state,metadata FROM attempts JOIN provenance USING(id)
                WHERE stage IN ('portfolio-fixed','portfolio-demo') ORDER BY attempts.rowid""")]
    if len(rows) != 9 or len({r.label for r in rows}) != 9:
        raise ValueError("Incomplete diagnostic history")
    return rows


async def precision(case):
    if not case.ids:
        return None  # Fixed contexts bypassed retrieval.
    sample = SingleTurnSample(retrieved_context_ids=list(case.ids), reference_context_ids=["0"])
    return await IDBasedContextPrecision().single_turn_ascore(sample)


class LocalQueries(BaseRagasEmbedding):
    def __init__(self):
        from .portfolio import DemoExplorer
        self.bge = DemoExplorer(Path(__file__).resolve().parents[1], "bert")._model("dense")

    def embed_text(self, text, **kwargs):
        return self.bge.encode([text], query=True)[0].tolist()

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


class Judge(InstructorBaseRagasLLM):
    """Three structured requests maximum per answer. Transport supplied only in tests."""
    def __init__(self, transport):
        self.transport = transport
        self.estimates = []
        self.statements = []

    def generate(self, *args, **kwargs):
        raise RuntimeError("Use asynchronous scoring")

    async def agenerate(self, prompt, response_model):
        from openai.lib._pydantic import to_strict_json_schema
        step = len(self.estimates)
        order = ("StatementGeneratorOutput", "NLIStatementOutput", "AnswerRelevanceOutput")
        if step >= len(order) or response_model.__name__ != order[step]:
            raise ValueError("Unexpected judge call")
        wire = adapter._options()
        wire["response_format"]["json_schema"].update(
            name=order[step], schema=to_strict_json_schema(response_model))
        wire["messages"] = [dict(role="user", content=prompt)]
        count = len(tokens.encoder().encode_ordinary(json.dumps(wire, ensure_ascii=False))) + tokens.MARGIN
        tokens.check_limits(count, 0, wire["max_completion_tokens"])
        self.estimates.append(count)
        result = response_model.model_validate(self.transport(wire), strict=True)
        if step == 0:
            self.statements = result.statements
            if not self.statements or any(not s.strip() for s in self.statements):
                raise ValueError("No usable statements")
        elif step == 1:
            if ([v.statement for v in result.statements] != self.statements
                    or any(v.verdict not in (0, 1) for v in result.statements)):
                raise ValueError("Unmatched verdicts")
        elif not result.question.strip() or result.noncommittal not in (0, 1):
            raise ValueError("Invalid reverse question")
        return result


async def model_metrics(case, judge, embeddings):
    if case.status != "answer" or not case.answer.strip():
        return None
    args = dict(user_input=case.question, response=case.answer)
    faith = await Faithfulness(llm=judge).ascore(**args, retrieved_contexts=list(case.contexts))
    relevance = await AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=1).ascore(**args)
    if not all(math.isfinite(x.value) for x in (faith, relevance)):
        raise ValueError("Undefined judge result")
    return dict(faithfulness=faith.value, answer_relevancy=relevance.value)


async def rehearse(rows):
    """Exercise real prompts and local embeddings. Discard all simulated scores."""
    embeddings = LocalQueries()
    estimates = []
    for case in rows:
        if case.status != "answer":
            continue
        replies = iter([
            dict(statements=[case.answer]),
            dict(statements=[dict(statement=case.answer, reason="fixture", verdict=1)]),
            dict(question=case.question, noncommittal=0),
        ])
        judge = Judge(lambda wire: next(replies))
        await model_metrics(case, judge, embeddings)
        estimates.extend(judge.estimates)
    return estimates


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Rehearse judge prompts and local BGE")
    args = parser.parse_args()
    rows = historical()
    print("Local ID precision only. No model scores. Small selected sample.")
    for case in rows:
        score = await precision(case)
        print(case.label, case.status, "ID precision", "n/a" if score is None else f"{score:.3f}")
    n = sum(c.status == "answer" for c in rows)
    print(f"{n}/{len(rows)} available answers. Proposed maximum {3*n} judge calls, USD {3*n*budget.FULL}.")
    if args.mock:
        estimates = await rehearse(rows)
        print(f"Mock only. {len(estimates)} prompts, {sum(estimates)} estimated input tokens. No paid calls.")


if __name__ == "__main__":
    asyncio.run(main())

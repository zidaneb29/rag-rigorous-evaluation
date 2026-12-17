"""Exercise the pinned metrics without a model service or private inputs."""
import asyncio
import unittest
from unittest.mock import Mock, patch

from rag_eval import ragas_eval as ev


class Vectors(ev.BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        return [1., 0.]

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


CASE = ev.Case("example", "Which color?", ("Blue.",), ("0","2","4"), "answer", "Blue.")


def replies():
    return [dict(statements=["Blue."]),
            dict(statements=[dict(statement="Blue.", reason="Explicit", verdict=1)]),
            dict(question="Which color?", noncommittal=0)]


class Metrics(unittest.TestCase):
    def test_offline_metrics(self):
        transport = Mock(side_effect=replies())
        judge = ev.Judge(transport)
        scores = asyncio.run(ev.model_metrics(CASE, judge, Vectors()))
        self.assertEqual(scores, dict(faithfulness=1., answer_relevancy=1.))
        self.assertEqual(transport.call_count, 3)
        for call in transport.call_args_list:
            wire = call.args[0]
            self.assertFalse(wire["store"])
            self.assertEqual(wire["max_completion_tokens"],1024)
        self.assertAlmostEqual(asyncio.run(ev.precision(CASE)), 1/3)

    def test_unscored(self):
        for status in ("failed or unverified", "malformed or invalid citation", "text unavailable", "abstention"):
            case = ev.Case("fixed-1", "?", ("text",), (), status)
            self.assertIsNone(asyncio.run(ev.precision(case)))
            self.assertIsNone(asyncio.run(ev.model_metrics(case, None, None)))

    def test_invalid_judge_or_timeout_stops(self):
        for failure in (dict(statements=[]), TimeoutError()):
            transport = Mock(side_effect=[replies()[0], failure])
            with self.assertRaises((TimeoutError, ValueError)):
                asyncio.run(ev.model_metrics(CASE, ev.Judge(transport), Vectors()))
            self.assertEqual(transport.call_count,2)

    def test_over_budget_prompt_never_sent(self):
        transport = Mock()
        with patch.object(ev.tokens, "encoder") as encoder:
            encoder.return_value.encode_ordinary.return_value = range(2049)
            with self.assertRaises(ValueError):
                asyncio.run(ev.model_metrics(CASE, ev.Judge(transport), Vectors()))
        transport.assert_not_called()

    def test_source_and_citation_boundary(self):
        paper = ev.PAPERS["bert"]
        name = "portfolio-" + ev.adapter.request_digest(paper.questions[0], tuple(
            s[1] for s in paper.sections[:3]))
        record = dict(paper="bert", chunks=["0","1","2"], method="dense", valid=True,
                      model=ev.adapter.MODEL, returned=ev.adapter.MODEL, service_tier="default", spot="mock")
        def restore(**changes):
            return ev.restore(name, "portfolio-demo", "estimated", record | changes, [])
        for changes in (dict(paper="private"), dict(chunks=["0","1","3"]), dict(chunks=["1"]*3)):
            with self.assertRaises(ValueError):
                restore(**changes)
        with patch.object(ev, "open_event", return_value=dict(state="answer", claims=[
                dict(text="Example", citations=["P4"])])):
            self.assertEqual(restore().status,"malformed or invalid citation")
            self.assertEqual(restore(valid=False).status,"failed or unverified")

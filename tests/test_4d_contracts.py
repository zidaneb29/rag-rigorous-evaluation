import json
import unittest

from hypothesis import given, strategies as st

ABSTAIN = '{"result":{"state":"abstain"}}'


def answer(ids):
    return json.dumps(dict(result=dict(state="answer", claims=[dict(text="Blue", citations=ids)])))


class ContractTests(unittest.TestCase):
    def test_reject_incoherent_states(self):
        from rag_eval.phase4d_v1.contracts import parse
        self.assertTrue(parse(ABSTAIN, ()).valid)
        for raw in ['{"result":{"state":"abstain","claims":[]}}',
                    '{"result":{"state":"answer","claims":[]}}',
                    '{"result":{"state":"answer","state":"abstain"}}',
                    answer(["P1"]).replace('"answer"', '"abstain"'),
                    answer(["P1"]).replace("Blue", " "), answer([1]), answer([])]:
            self.assertFalse(parse(raw, ("P1",)).valid)

    @given(st.lists(st.sampled_from(["P1", "P2", "X", ""]), max_size=7))
    def test_lossless(self, ids):
        from rag_eval.phase4d_v1.contracts import parse
        r = parse(answer(ids), ("P1", "P2"))
        self.assertEqual(r.raw, answer(ids))
        self.assertEqual(r.claims[0].citations, tuple(ids))
        self.assertEqual(r.display[0], tuple(dict.fromkeys(i for i in ids if i in ("P1", "P2"))))
        self.assertEqual(r.valid, bool(ids) and len(set(ids)) == len(ids) and set(ids) <= {"P1", "P2"})

    def test_failed_envelopes(self):
        from rag_eval.phase4d_v1.status import classify
        ok = dict(http=200, finish="stop", complete=True, choices=1)
        self.assertEqual(classify(ABSTAIN, (), **ok).kind, "abstain")
        for change in [dict(http=429), dict(complete=False), dict(finish="length"),
                       dict(error="timeout"), dict(refusal=True), dict(choices=2)]:
            self.assertEqual(classify(ABSTAIN, (), **(ok | change)).kind, "failed")
        self.assertEqual(classify(answer(["X"]), ("P1",), **ok).kind, "failed")

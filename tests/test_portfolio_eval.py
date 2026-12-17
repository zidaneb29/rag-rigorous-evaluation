from unittest import TestCase
from rag_eval import portfolio_eval as evaluation
from test_4d_contracts import ABSTAIN, answer


class Evaluation(TestCase):
    def setUp(self):
        self.case = dict(context="S", complete_sets=[["blue"]], support=["P1"], visible=[{"id":"P1"}])

    def test_fixed_metrics(self):
        rows = [evaluation.measure(self.case, answer(["P1"])),
                evaluation.measure(self.case, answer(["P2"])),
                evaluation.measure(self.case, ABSTAIN),
                evaluation.measure(dict(self.case,context="I"), ABSTAIN),
                evaluation.measure(dict(self.case,context="U"), answer(["P1"]))]
        stats = evaluation.summary(rows)
        self.assertEqual(stats["valid"], [4,5])
        self.assertEqual(stats["valid_links"], [2,3])
        self.assertEqual(stats["sufficient_answered"], [1,3])
        self.assertEqual(stats["abstention_on_insufficient"], [1,1])
        self.assertEqual(stats["false_abstentions"], [1,3])
        self.assertEqual(stats["normalized_match"], [1,3])
        self.assertEqual(stats["unresolved"], 1)
        self.assertAlmostEqual(stats["mean_token_f1"], 1/3)

    def test_failure_and_partial_match(self):
        self.assertFalse(evaluation.measure(self.case, "broken")["valid"])
        score = evaluation.measure(self.case, answer(["P1"]).replace("Blue", "blue tile"))
        self.assertAlmostEqual(score["f1"], 2/3)
        self.assertFalse(score["match"])
        self.assertIsNone(evaluation.summary([])["mean_token_f1"])

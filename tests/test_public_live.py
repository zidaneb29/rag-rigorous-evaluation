import json
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from rag_eval import public_live, portfolio_api as api
from test_portfolio import ROOT, app
from test_4d_adapter import reply


class PersonalTests(unittest.TestCase):
    def setUp(self):
        self.mode = public_live.Personal(1)
        self.enterContext(patch.object(api.budget.Ledger, "transaction", side_effect=AssertionError))
        self.key = self.enterContext(patch.object(api, "read_key", return_value="fixture"))
        self.body = dict(reply(), service_tier="default")
        self.send = self.enterContext(patch.object(api, "supervise", side_effect=lambda *args:
            (200, "req-test", json.dumps(self.body))))
        self.hits = app.DemoExplorer(ROOT).search("example", app.DEMO, "bm25", 3)

    def test_explicit_submit_and_limit(self):
        self.enterContext(patch.object(public_live, "session", self.mode))
        ui = AppTest.from_file(str(ROOT/"streamlit_app.py"), default_timeout=15)
        ui.query_params["view"] = "ask"
        ui.run().button[0].click().run()
        self.key.assert_not_called()
        ui.button(key="ask_live").click().run().run()
        self.assertFalse(ui.exception or ui.error)
        self.assertTrue(any("GPT-5.4" in h.value for h in ui.subheader))
        self.assertRaises(ValueError, self.mode.generate, "different", self.hits)
        self.send.assert_called_once()

    def test_no_replay_and_abstain(self):
        mode = public_live.Personal(2)
        self.body["choices"][0]["message"]["content"] = '{"result":{"state":"abstain"}}'
        self.assertEqual(mode.generate("a", self.hits)["state"], "abstain")
        self.assertRaises(ValueError, mode.generate, "a", self.hits)
        self.key.assert_called_once()

    def test_tampering_and_cancellation(self):
        self.key.return_value = ""
        self.assertRaises(ValueError, self.mode.generate, "q", self.hits)
        self.hits["passages"][0]["text"] = "foreign"
        self.assertRaises(ValueError, self.mode.generate, "q", self.hits)
        self.key.assert_called_once()
        self.send.assert_not_called()
        self.assertFalse(self.mode.sent)

    def test_timeout_and_bad_citation_stop(self):
        self.body["choices"][0]["message"]["content"] = self.body["choices"][0]["message"]["content"].replace("P1","P9")
        for timeout in (False, True):
            mode = public_live.Personal(2)
            if timeout:
                self.send.side_effect = TimeoutError
            for question in ("a","b"):
                self.assertRaises(ValueError, mode.generate, question, self.hits)
            self.assertEqual(len(mode.sent), 1)
        self.assertEqual(self.send.call_count, 2)

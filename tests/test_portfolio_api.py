"""Provider boundary tests use only temporary databases, fabricated replies and a dummy input."""
import json
from unittest.mock import patch
from unittest import TestCase

import test_4d_amendment as fixtures
from test_4d_adapter import reply
from test_4d_contracts import ABSTAIN, answer
from test_portfolio import ROOT
from rag_eval import portfolio as app, portfolio_api as api
from rag_eval.phase4d_v1 import amendment, budget


class Provider(TestCase):
    pin = fixtures.Amendment.pin

    def setUp(self):
        fixtures.Amendment.setUp(self)
        with self.book.transaction() as db:
            self.enterContext(patch.object(api, "SMOKE", amendment.smoke_digest(db)))
        self.enterContext(patch.dict(api.APPROVED, {"demo": 2}))
        self.secret = self.enterContext(patch.object(api, "read_key", return_value="dummy"))
        self.network = self.enterContext(patch.object(api, "supervise"))
        self.body = dict(reply(), service_tier="default")
        self.network.side_effect = lambda *a: (200, "req-test", json.dumps(self.body).encode())
        self.question = "How many sensors were tested?"
        self.rows = app.DemoExplorer(ROOT).search(self.question, app.DEMO, "bm25", 3)

    def send(self, q=None):
        return api.generate(q or self.question, self.rows)

    def test_paper_smoke_retrieves_and_stops_replay(self):
        from run_app import validate_papers
        from test_portfolio import Encoder
        with patch.object(app.DemoExplorer, "_model", return_value=Encoder()):
            validate_papers()
            with self.assertRaises(ValueError):
                validate_papers()
        self.secret.assert_called_once()
        self.assertEqual(self.network.call_count,3)
        with self.book.transaction() as db:
            records = [json.loads(r[0]) for r in db.execute(
                "SELECT metadata FROM provenance JOIN attempts USING(id) WHERE stage='portfolio-demo' ORDER BY attempts.rowid")]
        self.assertEqual([r["paper"] for r in records], ["bert","sbert","dpr"])
        for call, rec in zip(self.network.call_args_list, records):
            content = json.loads(call.args[1]["messages"][1]["content"])
            paper = app.PAPERS[rec["paper"]]
            self.assertEqual(content["question"], paper.questions[0])
            self.assertEqual([p["text"] for p in content["passages"]],
                             [paper.sections[int(i)][1] for i in rec["chunks"]])
            self.assertGreater(rec["retrieval_ms"],0)
            self.assertEqual(api.open_event(rec["spot"])["claims"][0]["text"],"Blue")

    def test_paper_smoke_no_retry(self):
        from run_app import validate_papers
        from test_portfolio import Encoder
        self.network.side_effect = TimeoutError
        with patch.object(app.DemoExplorer, "_model", return_value=Encoder()):
            self.assertRaises(ValueError,validate_papers)
            self.assertRaises(ValueError,validate_papers)
        self.assertEqual(self.network.call_count,1)
        self.assertEqual(self.book.summary()["unknown"],1)

    def six_cases(self):
        cases = [dict(question=f"Private fixture {i}?", visible=[dict(id="P1",text="Blue sample.")],
                      context="I" if i in (3,6) else "S", complete_sets=[["Blue"]]) for i in range(1,7)]
        self.enterContext(patch("rag_eval.portfolio_eval.fixed_cases", return_value=cases))

    def test_six_one_prompt_cost_and_replay(self):
        self.six_cases()
        report = api.run_six()
        self.assertEqual(report["valid"],[6,6])
        self.assertEqual(report["tokens"],2940)
        self.assertEqual(budget.Decimal(report["estimated_usd"]),budget.Decimal("0.004149"))
        self.assertEqual(len(report["spot_checks"]),3)
        self.assertEqual(self.book.total(),budget.Decimal("0.055296"))
        self.assertRaises(ValueError,api.run_six)
        self.secret.assert_called_once()
        self.assertEqual(self.network.call_count,6)
        with self.book.transaction() as db:
            saved=" ".join(db.iterdump())
        self.assertNotIn("Blue",saved)
        self.assertNotIn("dummy",saved)
        self.assertNotIn("Private fixture",saved)

    def test_six_stops_before_third_on_error(self):
        self.six_cases()
        self.network.side_effect=[(200,"req",json.dumps(self.body).encode()),TimeoutError()]
        self.assertRaises(ValueError,api.run_six)
        self.assertRaises(ValueError,api.run_six)
        self.assertEqual(self.network.call_count,2)
        self.assertEqual(self.book.summary()["unknown"],1)

    def test_six_preflight_rejects_insufficient_headroom(self):
        self.six_cases()
        with patch.object(budget,"LIMIT",55295):
            self.assertRaises(ValueError,api.run_six)
        self.secret.assert_not_called()
        self.network.assert_not_called()

    def test_citations_and_reservation(self):
        self.body["choices"][0]["message"]["content"] = answer(["P1"]).replace("Blue","48 sensors")
        result = self.send()
        self.assertEqual(result["claims"], [{"text":"48 sensors", "citations":["P1"]}])
        self.assertEqual(result["usage"]["total"],490)
        self.assertEqual(self.book.total(),budget.Decimal("0.024576"))
        wire = self.network.call_args.args[1]
        self.assertEqual(wire["model"],"gpt-5.4-mini-2026-03-17")
        self.assertFalse(wire["store"])
        self.assertEqual(json.loads(wire["messages"][1]["content"])["passages"][0]["text"],
                         self.rows["passages"][0]["text"])
        self.assertRaises(ValueError,self.send)
        self.assertEqual(self.network.call_count,1)
        with self.book.transaction() as db:
            saved = " ".join(db.iterdump())
        for text in (self.question, "refrigerated", "48 sensors", "dummy"):
            self.assertNotIn(text,saved)

    def test_abstain_and_cap(self):
        self.body["choices"][0]["message"]["content"] = ABSTAIN
        self.assertEqual(self.send()["state"],"abstain")
        self.send("Any grants?")
        self.assertRaises(ValueError,self.send,"Which city?")
        self.assertEqual(self.network.call_count,2)

    def test_eligibility_before_secret(self):
        self.rows["passages"][-1]["text"] = "private replacement"
        self.assertRaises(ValueError,self.send)
        self.secret.assert_not_called()
        self.network.assert_not_called()
        self.assertEqual(self.book.summary()["stages"],{"smoke":3})

    def test_no_grant_or_money(self):
        with patch.dict(api.APPROVED,clear=True):
            self.assertRaises(ValueError,self.send)
        with patch.object(budget,"LIMIT",24575):
            self.assertRaises(ValueError,self.send)
        self.secret.return_value = ""
        self.assertRaises(ValueError,self.send)
        self.network.assert_not_called()
        self.assertEqual(self.book.summary()["stages"],{"smoke":3})

    def test_invalid_citation_stops(self):
        self.body["choices"][0]["message"]["content"] = answer(["P4"])
        self.assertRaises(ValueError,self.send)
        self.assertRaises(ValueError,self.send,"Another question?")
        self.assertEqual(self.network.call_count,1)
        self.assertEqual(self.book.summary()["unknown"],1)

    def test_timeout_no_retry(self):
        self.network.side_effect = TimeoutError("private")
        self.assertRaises(ValueError,self.send)
        self.assertRaises(ValueError,self.send,"Another question?")
        self.assertEqual(self.network.call_count,1)
        self.assertEqual(self.book.total(),budget.Decimal("0.024576"))

    def test_stale_identity(self):
        self.body["model"]="alias"
        self.assertRaises(ValueError,self.send)
        self.assertEqual(self.book.summary()["unknown"],1)

    def test_fixed_calls_have_distinct_consent_and_persist_only_metrics(self):
        entry = dict(question="Private fixture?", visible=[dict(id="P1",text="Blue sample.")],
                     context="S", complete_sets=[["Blue"]])
        with patch("rag_eval.portfolio_eval.fixed_cases", return_value=[entry]):
            self.assertRaises(ValueError,api.generate_fixed,1)
            self.secret.assert_not_called()
            with patch.dict(api.APPROVED, {"fixed":1}):
                api.generate_fixed(1)
                self.assertRaises(ValueError,api.generate_fixed,1)
            self.assertEqual(api.fixed_summary()["normalized_match"],[1,1])
        with self.book.transaction() as db:
            self.assertNotIn("Private fixture"," ".join(db.iterdump()))

    def test_overlong_preflight(self):
        self.assertRaises(ValueError,self.send,"文"*1001)
        self.secret.assert_not_called()
        self.network.assert_not_called()

    def test_bad_fixed_citation_counts_as_a_link_and_failure(self):
        entry = dict(question="Shade?", visible=[dict(id="P1",text="Blue sample.")],
                     context="S", complete_sets=[["Blue"]])
        self.body["choices"][0]["message"]["content"] = answer(["P9"])
        with patch("rag_eval.portfolio_eval.fixed_cases", return_value=[entry]), patch.dict(api.APPROVED, {"fixed":1}):
            self.assertRaises(ValueError, api.generate_fixed, 1)
        report = api.fixed_summary()
        self.assertEqual(report["valid_links"], [0,1])
        self.assertEqual(report["valid"], [0,1])
        self.assertEqual(report["normalized_match"], [0,1])

    def test_late_valid_body_gets_no_credit(self):
        entry = dict(question="Shade?", visible=[dict(id="P1",text="Blue sample.")],
                     context="S", complete_sets=[["Blue"]])
        with patch("rag_eval.portfolio_eval.fixed_cases", return_value=[entry]), patch.dict(api.APPROVED, {"fixed":1}), patch.object(api,"monotonic",side_effect=[0,120]):
            self.assertRaises(ValueError, api.generate_fixed, 1)
        self.assertEqual(api.fixed_summary()["normalized_match"], [0,1])

    def test_live_button_is_explicit_and_does_not_repeat(self):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_file(str(ROOT/"streamlit_app.py"), default_timeout=15).run()
        ui.radio(key="page").set_value("Ask a Paper").run()
        self.network.assert_not_called()
        ui.button[0].click().run()
        self.network.assert_not_called()
        ui.button(key="ask_live").click().run()
        self.assertFalse(ui.exception)
        self.assertTrue(any("Blue" in item.value for item in ui.text))
        ui.run()
        self.assertEqual(self.network.call_count,1)

    def test_shared_ceiling_on_failure(self):
        self.network.side_effect = lambda *a: (429, "req", b"private message")
        self.assertRaises(ValueError, self.send)
        self.assertEqual(self.book.summary()["unknown"],1)

    def test_local_launcher_limit_is_cumulative(self):
        from run_app import configure_live
        with patch.dict(api.APPROVED, clear=True):
            self.assertRaises(ValueError, configure_live, 0)
            self.assertRaises(ValueError, configure_live, 30)
            configure_live(1)
            self.secret.assert_not_called()
            self.network.assert_not_called()
            self.send()
            self.assertRaises(ValueError, configure_live, 1)
            self.assertRaises(ValueError, self.send, "Different question?")
            self.assertEqual(self.network.call_count, 1)

    def test_real_paper_with_all_rankers_fits_verified_wire(self):
        from test_portfolio import Encoder
        from rag_eval.phase4d_v1 import adapter
        for pid, paper in app.PAPERS.items():
            engine = app.DemoExplorer(ROOT, pid)
            with patch.object(engine, "_model", return_value=Encoder()):
                for method in ("bm25","dense","hybrid","reranked"):
                    result = engine.search(paper.questions[0],pid,method,3)
                    counts = adapter.counts("Which method?",tuple(p["text"] for p in result["passages"]))
                    self.assertLessEqual(counts["estimate"],2048)
                    self.assertLessEqual(counts["evidence_tokens"],1250)

    def test_real_paper_wire_and_mixed_sources(self):
        hits = app.DemoExplorer(ROOT, "bert").search("What is masked?", "bert", "bm25", 3)
        other = app.DemoExplorer(ROOT, "dpr").search("negatives", "dpr", "bm25", 3)
        for replacement in (other["passages"][0], dict(hits["passages"][1], text="Uncleared")):
            mixed = [*hits["passages"]]
            mixed[1] = replacement
            self.assertRaises(ValueError, api.generate, "test", dict(hits, passages=mixed))
        self.secret.assert_not_called()
        self.network.assert_not_called()
        self.body["choices"][0]["message"]["content"] = ABSTAIN
        self.assertEqual(api.generate("What is masked?", hits)["state"], "abstain")
        wire = self.network.call_args.args[1]
        self.assertEqual(json.loads(wire["messages"][1]["content"])["passages"],
                         [dict(id=f"P{i}", text=p["text"]) for i,p in enumerate(hits["passages"],1)])
        self.assertRaises(ValueError, api.generate, "What is masked?", hits)
        self.assertEqual(self.network.call_count, 1)

    def test_live_paper_ui(self):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_file(str(ROOT/"streamlit_app.py"), default_timeout=15)
        ui.query_params["view"] = "ask"
        ui.run()
        ui.selectbox(key="ask_paper").set_value("bert").run()
        ui.button[0].click().run()
        self.assertFalse(ui.exception)
        self.network.assert_not_called()
        self.assertEqual(len(ui.expander), 3)
        self.body["choices"][0]["message"]["content"] = ABSTAIN
        ui.button(key="ask_live").click().run()
        self.assertFalse(ui.exception)
        self.assertTrue(any("Insufficient" in x.value for x in ui.info))
        self.assertTrue(any("GPT-5.4" in x.value for x in ui.subheader))
        self.assertFalse(any("Mock answer" in x.value for x in ui.subheader))
        ui.selectbox(key="ask_paper").set_value("dpr").run()
        self.assertFalse(ui.expander)
        self.assertEqual(self.network.call_count, 1)

"""Offline demo. No model, development archive, provider or production ledger."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest
from rag_eval import portfolio as app

ROOT = Path(__file__).resolve().parents[1]


class Encoder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 2), dtype=np.float32)

    def score(self, query, passages):
        return [int('48' in text) for text in passages]


class Demo(unittest.TestCase):
    def test_backend_selector_and_memory_fallback(self):
        ui = AppTest.from_file(str(ROOT/"streamlit_app.py"), default_timeout=15)
        ui.query_params["view"] = "ask"
        ui.run()
        ui.radio(key="ask_method").set_value("dense").run()
        self.assertEqual(ui.radio(key="ask_backend").value, "memory")
        ui.radio(key="ask_backend").set_value("pgvector").run()
        with patch("rag_eval.pg_store.connect", side_effect=RuntimeError("private error")):
            ui.button[0].click().run()
        self.assertTrue(ui.error)
        self.assertNotIn("private error",ui.error[0].value)
        ui.radio(key="ask_backend").set_value("memory").run()
        ui.radio(key="ask_method").set_value("bm25").run()
        ui.button[0].click().run()
        self.assertFalse(ui.exception or ui.error)
        self.assertTrue(ui.expander)

    def test_licensed_sources_and_citation_ranks(self):
        for pid, term in (("bert", "15%"), ("sbert", "mean"), ("dpr", "100 words")):
            engine = app.DemoExplorer(ROOT, pid)
            paper = app.PAPERS[pid]
            with patch.object(engine, "_model", return_value=Encoder()):
                for method in ("bm25", "dense", "hybrid", "reranked"):
                    hits = engine.search(paper.questions[0], pid, method, 3)
                    self.assertTrue(app.eligible(hits))
                    self.assertTrue(all(p["paper_id"] == pid for p in hits["passages"]))
            for question in paper.questions:
                hits = engine.search(question, pid, "bm25", 3)
                claim, = app.preview(question, hits)["claims"]
                cited = hits["passages"][int(claim["citations"][0][1:])-1]
                self.assertEqual(cited["text"], claim["text"])
                self.assertIn("#page=", paper.page_url(cited["chunk_id"]))
                if question == paper.questions[0]:
                    self.assertIn(term, claim["text"].lower())

    def test_paper_selector_clears_prior_preview(self):
        ui = AppTest.from_file(str(ROOT/"streamlit_app.py"), default_timeout=15)
        ui.query_params["view"] = "ask"
        ui.run()
        ui.button[0].click().run()
        ui.selectbox(key="ask_paper").set_value("dpr").run()
        self.assertFalse(ui.exception)
        self.assertFalse(ui.expander)
        ui.button[0].click().run()
        self.assertTrue(any("100 words" in t.value for t in ui.text))
        self.assertTrue(any("CC BY 4.0" in t.value for t in ui.caption))
        self.assertFalse(any(b.key == "ask_live" for b in ui.button))

    def test_search_and_inspection(self):
        engine = app.DemoExplorer(ROOT)
        result = engine.search("How many sensors were tested?", app.DEMO, "bm25", 3)
        self.assertIn("48", result["passages"][0]["text"])
        self.assertTrue(app.eligible(result))
        answer = app.preview("How many sensors were tested?", result)
        self.assertEqual(answer["claims"][0]["citations"], ["P1"])
        self.assertIn("48", answer["claims"][0]["text"])
        self.assertEqual(app.preview("Who funded the study?", result)["state"], "abstain")
        self.assertEqual(app.preview("How many sensors were tested?", dict(result, passages=result["passages"][1:]))["state"], "abstain")

    def test_ranking_modes(self):
        engine = app.DemoExplorer(ROOT)
        with patch.object(engine, "_model", return_value=Encoder()):
            for method in ("bm25", "dense", "hybrid", "reranked"):
                result = engine.search("sensors", app.DEMO, method, 3)
                self.assertTrue(app.eligible(result))
                self.assertEqual(len(result["passages"]), 3)
                self.assertEqual(result["method"], method)
            self.assertIn("48", result["passages"][0]["text"])

    def test_actual_passages_required(self):
        result = app.DemoExplorer(ROOT).search("sensors", app.DEMO, "bm25", 3)
        for field, replacement in (("text","private"), ("paper_id","dev"), ("chunk_id","other")):
            rows = [*result["passages"]]
            rows[-1] = dict(rows[-1], **{field:replacement})
            self.assertFalse(app.eligible(dict(result, passages=rows)))
        self.assertFalse(app.eligible(dict(result, paper_id="dev")))
        self.assertFalse(app.eligible(dict(result, passages=[])))

    def test_streamlit_demo(self):
        ui = AppTest.from_file(str(ROOT/"streamlit_app.py"), default_timeout=15).run()
        ui.radio(key="page").set_value("Ask a Paper").run()
        self.assertFalse(ui.exception)
        self.assertTrue(any("mock" in x.value.lower() for x in ui.caption))
        ui.button[0].click().run()
        self.assertFalse(ui.exception)
        self.assertTrue(any("48" in item.value and "P1" in item.value for item in ui.text))
        self.assertTrue(ui.expander)
        self.assertTrue(any("ms" in m.value for m in ui.metric))
        ui.text_input(key="ask_question").set_value("Who funded the study?").run()
        self.assertFalse(ui.expander)
        ui.button[0].click().run()
        self.assertTrue(any("insufficient" in item.value.lower() for item in ui.info))
        self.assertFalse(ui.exception)

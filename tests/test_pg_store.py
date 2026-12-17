"""Set RAG_PG_TEST=1 on the local demo database for transactional integration checks."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from rag_eval.portfolio import DemoExplorer, DEMO, eligible
from rag_eval import pg_store as pg

ROOT = Path(__file__).resolve().parents[1]


class Encoder:
    def encode(self, texts, *, query=False):
        v = np.zeros((len(texts),384), dtype=np.float32)
        for i in range(len(texts)):
            v[i,0 if query else i] = 1
        return v


class Boundaries(unittest.TestCase):
    def test_invalid_vector(self):
        for v in (np.zeros(384), np.ones(383), np.full(384, np.nan)):
            with self.assertRaises(ValueError):
                pg.vector(v)

    def test_memory_never_connects(self):
        with patch.object(pg, 'connect', side_effect=AssertionError):
            engine = DemoExplorer(ROOT)
            with patch.object(engine, '_model', return_value=Encoder()):
                self.assertTrue(eligible(engine.search("test", DEMO, "dense", 3)))

    def test_database_failure_has_local_fallback(self):
        with patch.object(pg, 'connect', side_effect=RuntimeError("connection refused")):
            engine = DemoExplorer(ROOT, "bert", backend="pgvector")
            with patch.object(engine, "_model", return_value=Encoder()):
                with self.assertRaises(RuntimeError):
                    engine.search("test","bert","dense",3)
                self.assertTrue(eligible(engine.search("test","bert","bm25",3)))


@unittest.skipUnless(os.environ.get("RAG_PG_TEST")=="1","Needs local pgvector test database")
class Integration(unittest.TestCase):
    def setUp(self):
        self.db = self.enterContext(pg.connect())
        self.enterContext(self.db.transaction(force_rollback=True))
        pg.initialize(self.db)
        self.enterContext(patch.object(pg,"connect",return_value=self.db))
        self.enterContext(patch.object(DemoExplorer,"_model",return_value=Encoder()))
        self.engine = DemoExplorer(ROOT,"bert",backend="pgvector")
        self.other = DemoExplorer(ROOT,"dpr",backend="pgvector")
        for index in (self.engine,self.other,self.engine):
            pg.ingest(self.db,index)
        self.engine = DemoExplorer(ROOT,"bert",backend="pgvector")

    def test_compare_shared_vectors(self):
        result = pg.compare(self.db, ["bert","dpr"], repeats=2)
        self.assertEqual(result["ordered_top3"], [6,6])
        self.assertEqual(result["timings_per_backend"], 12)
        self.assertLess(result["max_score_difference"], 1e-5)

    def test_idempotence_and_isolation(self):
        counts = self.db.execute("SELECT paper_id,count(*) FROM paperqa.passages WHERE paper_id IN ('bert','dpr') GROUP BY paper_id").fetchall()
        self.assertEqual(dict(counts), {"bert":6,"dpr":6})
        for method in ("dense","hybrid"):
            result = self.engine.search("wordpiece","bert",method,3)
            self.assertTrue(eligible(result))
            self.assertEqual(result["passages"][0]["chunk_id"], "0")
        self.assertIsNone(self.engine.vectors)
        self.assertEqual(self.db.execute("SELECT metadata->>'acl' FROM paperqa.documents WHERE paper_id='bert'").fetchone()[0],"N19-1423")

    def test_exact_scores_and_ties(self):
        engine = self.engine
        ids = [c.id for c in engine.chunks]
        query = Encoder().encode(["test"])[0]
        index = pg.Index(self.db, engine, Encoder())
        actual = index.search("test",6,"bert")
        self.assertEqual([c.id for c,_ in actual],ids)
        self.assertEqual([v for _,v in actual],[1,0,0,0,0,0])
        self.assertRaises(ValueError,index.search,"test",3,"dpr")
        self.assertRaises(ValueError,index.search,"test",3,"bert' OR true --")

    def test_stale_text_rejected_and_reingest_repairs(self):
        self.db.execute("UPDATE paperqa.passages SET body='changed' WHERE paper_id='bert' AND chunk_id='0'")
        with self.assertRaises(ValueError):
            self.engine.search("x","bert","dense",3)
        pg.ingest(self.db,self.engine)
        self.assertTrue(eligible(self.engine.search("x","bert","dense",3)))

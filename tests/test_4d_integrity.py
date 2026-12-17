from dataclasses import replace
from unittest import TestCase
from test_4d_metrics import pair, reviewed, stage
from rag_eval.phase4d_v1.metrics import score
from rag_eval.phase4d_v1.gates import decide


class Integrity(TestCase):
    def test_relabelled_refusal(self):
        from rag_eval.phase4d_v1.status import classify
        c,l = pair(1)
        refused = classify(c["outcome"].parsed.raw,("P1",),http=200,complete=True,
                           choices=1,finish="stop",refusal=True)
        with self.assertRaises(ValueError):
            reviewed([(c | dict(outcome=replace(refused,kind="answer",reason="")),l)])

    def test_unreviewed_dispatch(self):
        a,b = pair(1),pair(2,failed=True)
        plan = {"1":(True,"S"),"2":(True,"S"),"3":(False,"I")}
        try:
            m = score(reviewed([a]),scheduled=plan,attempts=[a[0],b[0]])
        except TypeError:
            self.fail("cannot report missing review")
        self.assertEqual(m["populations"],dict(scheduled=3,dispatched=2,completed=1,
                         reviewed=1,failed=1,valid=1,undispatched=1))
        self.assertEqual(m["review_coverage"],.5)
        self.assertIsNone(m["grounded"])
        self.assertEqual(m["bounds"]["grounded"],(.5,.5))

    def test_grounded_rejects_nonsemantic_forgery(self):
        from rag_eval.phase4d_v1.metrics import grounded
        c,l = reviewed([pair(1)])[0]
        self.assertFalse(grounded(c,l.model_copy(update={"claims":()})))

    def test_zero_dispatched(self):
        m = score([],scheduled={"x":(True,"S"),"y":(True,"I")})
        self.assertEqual(m["bounds"]["grounded"],(0,.5))
        self.assertIsNone(m["success_p50"])
        self.assertEqual(m.get("scheduled_denominators",{}).get("grounded"),2)

    def test_forged_response(self):
        c,l = pair(1)
        o = c["outcome"]
        for forged in [replace(o,kind="invented"),replace(o,reason="timeout"),
                       replace(o,parsed=replace(o.parsed,valid=False)),
                       replace(o,parsed=replace(o.parsed,display=((),)))]:
            with self.subTest(forged=forged), self.assertRaises(ValueError):
                reviewed([(c | dict(outcome=forged), l)])

    def test_gate_rechecks_join(self):
        batch = stage(4,4,2)
        c,l = batch[0]
        for change in [dict(id="wrong"),dict(digest="stale"),dict(claims=())]:
            forged = replace(batch, rows=((c,l.model_copy(update=change)),)+batch.rows[1:])
            self.assertEqual(decide("D1",forged,prior=(),authorized=True,design=True,
                                    operational=True,projected_usd=0),"blocked")

    def test_incomplete(self):
        rows = reviewed([pair(1),pair(2,positive=False,context="I",ids=None,failed=True)])
        plan = {"1":(True,"S"),"2":(False,"I"),"3":(True,"S"),"4":(False,"I")}
        try:
            m = score(rows,scheduled=plan)
        except TypeError:
            self.fail("scheduled metadata unsupported")
        self.assertEqual(m["populations"], dict(scheduled=4,dispatched=2,completed=1,
                         valid=1,failed=1,reviewed=2,undispatched=2))
        self.assertIsNone(m["grounded"])
        self.assertEqual(m["observed"]["grounded"],1)
        self.assertEqual(m["bounds"]["grounded"],(.5,1))
        self.assertEqual(m["bounds"]["appropriate"],(0,.5))
        self.assertEqual(m["scheduled_contexts"][True,"S"],2)
        with self.assertRaises(ValueError):
            score(rows,scheduled=plan | {"1":(False,"I")})

    def test_latency(self):
        c,l = pair(2,failed=True)
        m = score(reviewed([pair(1),(c | dict(seconds=10.),l)]))
        self.assertEqual(m.get("success_p50"),2)
        self.assertEqual(m["latency_p50"],6)
        self.assertAlmostEqual(m["latency_p95"],9.6)
        self.assertEqual(m["success_p95"],2)

    def test_no_spontaneous_ledger(self):
        from rag_eval.phase4d_v1.budget import Ledger
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as d, self.assertRaises(ValueError):
            Ledger("study","a"*64,"b"*64)

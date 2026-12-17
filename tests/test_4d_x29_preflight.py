import unittest
from unittest.mock import patch
import test_4d_x29 as base
from rag_eval.phase4d_v1 import x29_route as rt, budget, x29
from rag_eval.phase4d_v1.status import classify
from rag_eval.phase4d_v1.review import Case


class Preflight(unittest.TestCase):
    setUp=base.Route.setUp
    pin=base.Route.pin
    prepare=base.Route.prepare
    authorize=base.Route.authorize
    send=base.Route.send

    def next(self,t):
        return rt.run(self.book,self.bundle,"D1",t,"D11","D11",("text",),fixture=base.ok)

    def test_settlement_cannot_resume(self):
        self.prepare()
        t=self.authorize()
        with patch.object(rt,"supervise",side_effect=TimeoutError):
            self.send(t)
        self.book.settle("D10",budget.FULL)
        with patch.object(rt,"supervise",return_value=base.ok({})):
            with self.assertRaises(ValueError): self.next(t)
            note="Operator reviewed timeout and final charge"
            with self.assertRaises(ValueError):rt.continue_after(self.book,"D10","test",note)
            pin=rt.continuation_hash(self.book,"D10","test",note)
            with patch.dict(rt.CONTINUATIONS,{"D10":pin}):
                rt.continue_after(self.book,"D10","test",note)
                self.assertIn("continuation",self.book.recover("D10"))
                self.next(t)
                self.assertEqual(self.book.summary()["experimental"],2)

    def test_encrypt(self):
        from rag_eval.phase4d_v1.x29_storage import check_acl
        owner="S-1-5-21-1"
        check_acl(owner, [owner,"S-1-5-18","S-1-5-32-544"])
        with self.assertRaises(ValueError):check_acl(owner,[owner,"S-1-5-21-2"])
        self.prepare()
        t=self.authorize()
        with patch.object(rt,"supervise",return_value=base.ok({})):
            self.send(t)
        with self.book.transaction() as db:
            values=[r[0] for r in db.execute("SELECT value FROM events WHERE id='D10'")]
            self.assertTrue(all(v.startswith("DPAPI:") for v in values))
            self.assertNotIn(b'"content"',b"".join(v.encode() for v in values))
        self.assertIn("request",self.book.recover("D10"))
        with self.book.transaction() as db:
            db.execute("UPDATE events SET value='{}' WHERE id='D10' AND kind='request'")
        with self.assertRaises(ValueError):self.book.recover('D10')

    def test_late(self):
        self.prepare()
        t=self.authorize()
        with patch.object(rt,"monotonic",side_effect=[0,121,122,123,124]),patch.object(rt,"supervise",return_value=base.ok({})):
            result=self.send(t)
        self.assertEqual(result.outcome.reason,"timeout")
        self.assertTrue(self.book.recover("D10")["response"]["content"])
        with self.assertRaises(ValueError):self.book.accept_estimate("D10",owner="test")

    def test_truncated_provider_envelope(self):
        self.prepare()
        t=self.authorize()
        body=b'{"choices":[{"message":{"content":"Blue"}}],"debug":"private"'
        with patch.object(rt,"supervise",return_value=(200,"req",body)):
            result=self.send(t)
        captured=self.book.recover("D10")["response"]
        self.assertEqual(result.metadata["response_digest"],budget.digest("Blue"))
        self.assertEqual(captured["asserted_strings"],[["content","Blue"]])
        self.assertNotIn("private",str(captured))
        self.assertEqual(result.outcome.kind,"failed")

    def test_broken_citations(self):
        self.assertEqual(x29.diagnostics('{"text":"Blue","citations":["P1",3],"text":"Red"')[0].citations,("P1",))
        raw='{"result":{"state":"answer","claims":[{"text":"Blue","citations":3}]}}'
        out=classify(raw,("P1",),http=200,choices=1,finish="stop",complete=True)
        case=Case(id="a",positive=False,context="I",outcome=out,units=(),seconds=1)
        f=dict(context="I",positive=False,stage="D3",ordinal=1,units=(),revised=False)
        report=x29.report({"a":f},{"a":case},{})["all"]
        self.assertEqual(report["counts"]["asserted_I"],1)
        self.assertEqual(report["I"],[0,0,1])

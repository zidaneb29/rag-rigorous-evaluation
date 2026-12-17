import unittest, time, json
import functools
import multiprocessing
from unittest.mock import patch
from hypothesis import given, strategies as st
from test_4d_metrics import pair
from test_4d_adapter import reply
import test_4d_amendment as fixtures
from rag_eval.phase4d_v1 import x29 as x, x29_route as rt, budget, adapter
from rag_eval.phase4d_v1.review import Case, Label


def stalled(wire):
    time.sleep(10)


def hang(started, wire):
    started.set()
    time.sleep(20)


def ok(wire):
    return 200,"req1",json.dumps(dict(reply(),service_tier="default")).encode()


def fixture(i,ctx="S",positive=True,**kw):
    c,l=pair(i,**kw)
    c.update(context=ctx,positive=positive)
    if ctx=="U":
        c["units"]=()
        l.update(quality="unjudgeable",matched=())
    case=Case(**c)
    return case,x.record(case,Label(**l),"testkey")


class Score(unittest.TestCase):
    def test_known(self):
        pairs=[fixture(0,positive=False),fixture(1,ids=None),fixture(2,"I",ids=None),
               fixture(3,"I",failed=True),fixture(4,"U")]
        frame={str(i):dict(context=c.context,positive=c.positive,units=c.units,key="testkey",stage="D3",
                           ordinal=i+1,revised=False) for i,(c,l) in enumerate(pairs)}
        a={c.id:c for c,l in pairs}
        labels={c.id:l for c,l in pairs}
        s=x.report(frame,a,labels)["all"]
        self.assertEqual((s["S"],s["I"],s["U"]),([1,1,2],[1,1,2],1))
        self.assertEqual(x.report(frame,a,{})["all"]["S"],[0,1,2])
        self.assertEqual(x.report(frame,a,{})["all"]["I"],[1,1,2])
        self.assertEqual(x.report(frame,{}, {})["all"]["S"],[0,2,2])
        labels['0']['key']='stale'
        with self.assertRaises(ValueError):x.report(frame,a,labels)

    @given(st.booleans(),st.sampled_from(["S","I"]))
    def test_failures(self,positive,context):
        c,l=fixture(1,context,positive,failed=True)
        self.assertEqual(x.bounds(c,None,context),(0,0))

    def test_bad_link(self):
        c,l=fixture(1,links=("unsupported",))
        self.assertEqual(x.bounds(c,Label.model_validate_json(json.dumps(l['label'])),"S"),(0,0))

    def test_deadline(self):
        start=time.monotonic()
        with self.assertRaises(TimeoutError):rt.supervise(stalled,{},.3)
        self.assertLess(time.monotonic()-start,4)

    def test_active_deadline(self):
        event=multiprocessing.get_context("spawn").Event()
        start=time.monotonic()
        with self.assertRaises(TimeoutError):
            rt.supervise(functools.partial(hang,event),{},5)
        self.assertTrue(event.is_set())
        self.assertLess(time.monotonic()-start,8)


class Route(unittest.TestCase):
    setUp=fixtures.Amendment.setUp
    pin=fixtures.Amendment.pin

    def prepare(self):
        fixtures.a.PIN=None
        self.record_plan=self.plan["D1"]
        self.plan={s:{s+str(i):adapter.request_digest(s+str(i),("text",))
                      for i in range(n)} for s,n in budget.CAPS.items() if s!="smoke"}
        self.bundle=dict(owner="test",protocol="b"*64,keys="c"*64,clearance="d"*64,
                         freeze="e"*64,smoke=self.record["smoke"],blocked=True,
                         manifests={s:list(m.items()) for s,m in self.plan.items()})
        self.pins={}
        p=patch.object(rt,"PINS",self.pins)
        p.start()
        self.addCleanup(p.stop)

    def authorize(self):
        self.pins["D1"]=rt.release_hash(self.book,self.bundle,"D1")
        return rt.release(self.book,self.bundle,"D1")

    def send(self,t,fn=ok):
        return rt.run(self.book,self.bundle,"D1",t,"D10","D10",("text",),fixture=fn)

    def test_gate(self):
        self.prepare()
        with self.assertRaises(ValueError):rt.release(self.book,self.bundle,"D1")
        t=self.authorize()
        with self.assertRaises(ValueError):self.book.approve("D1",self.plan["D1"],owner="test")
        with self.assertRaises(ValueError):rt.release(self.book,self.bundle,"D2")
        with self.assertRaises(ValueError):self.book.record_decision(t,"pass",owner="test",approved=True,gate_digest="c"*64,report_digest="d"*64)
        self.assertEqual(self.send(t).outcome.kind,"answer")
        self.book.accept_estimate("D10",owner="test")
        self.assertEqual(str(self.book.total()),"0.024576")
        self.assertIn("response",self.book.recover("D10"))
        with self.assertRaises(ValueError):self.send(t)

    def test_wrong_pin(self):
        self.prepare()
        t=self.authorize()
        self.bundle["keys"]="a"*64
        with self.assertRaises(ValueError):self.send(t)
        self.assertEqual(self.book.summary()["experimental"],0)

    def test_previous_route(self):
        self.prepare()
        self.pin()
        self.book.approve("D1",self.record_plan,owner="test")
        fixtures.a.PIN=None
        with self.assertRaises(ValueError):self.authorize()

    def test_timeout_retained(self):
        self.prepare()
        t=self.authorize()
        with patch.object(rt,"LIMIT_SECONDS",.3):
            self.assertEqual(self.send(t,stalled).outcome.reason,"timeout")
        self.assertEqual(str(self.book.total()),"0.024576")
        with self.assertRaises(ValueError):self.send(t)

    def test_all_slots(self):
        self.prepare()
        with patch.object(rt,"supervise",return_value=ok({})):
            for stage,manifest in self.plan.items():
                self.pins[stage]=rt.release_hash(self.book,self.bundle,stage)
                token=rt.release(self.book,self.bundle,stage)
                for i in manifest:
                    rt.run(self.book,self.bundle,stage,token,i,i,("text",),fixture=ok)
                    self.book.accept_estimate(i,owner="test")
                with self.assertRaises(ValueError):
                    self.book.record_decision(token,"pass",owner="test",approved=True,
                                              gate_digest="c"*64,report_digest="d"*64)
        self.assertEqual(self.book.summary()["experimental"],29)
        self.assertEqual(str(self.book.total()),"0.196608")
        with self.book.transaction() as db:
            self.assertEqual(fixtures.a.smoke_digest(db),self.record["smoke"])
            self.assertFalse(db.execute("SELECT count(*) FROM stages WHERE verdict='pass'").fetchone()[0])

    def test_campaign_limit(self):
        self.prepare()
        token=self.authorize()
        with patch.object(budget,"LIMIT",24575):
            with self.assertRaises(ValueError):self.send(token)
        self.assertEqual(self.book.summary()["experimental"],0)

    def test_prior_frame_cannot_change(self):
        self.prepare()
        t=self.authorize()
        with patch.object(rt,"supervise",return_value=ok({})):
            for i in self.plan["D1"]:
                rt.run(self.book,self.bundle,"D1",t,i,i,("text",),fixture=ok)
                self.book.accept_estimate(i,owner="test")
        self.bundle["keys"]="f"*64
        with self.assertRaises(ValueError):rt.release_hash(self.book,self.bundle,"D2")

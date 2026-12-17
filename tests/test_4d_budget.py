import unittest
from unittest.mock import patch
from rag_eval.phase4d_v1 import budget
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory


class BudgetTests(unittest.TestCase):
    def test_unbound_decision(self):
        self.approve("D1",list("abcdef"))
        with self.assertRaises(ValueError):
            self.book.record_decision(self.permissions["D1"],"fail",owner="Jo",approved=False)

    def test_bound_decision(self):
        self.approve("D1",list("abcdef"))
        try:
            self.book.record_decision(self.permissions["D1"],"fail",owner="Jo",approved=False,
                                      gate_digest="d"*64,report_digest="f"*64)
        except TypeError:
            self.fail("decision lacks evidence binding")
        with self.book.transaction() as db:
            self.assertEqual(db.execute("SELECT gate_hash,report_hash FROM stages").fetchone(),
                             ("d"*64,"f"*64))

    def test_unconfirmed_cost(self):
        self.reserve("x")
        self.book.record_response("x",dict(service_tier="default",prompt=1000,cached=100,output=200,reasoning=50,
                                          reason="",http=200))
        self.assertEqual(self.book.summary().get("estimated_usd"),D("0.0015825"))
        self.book.accept_estimate("x",owner="Jo")
        self.assertEqual(self.book.total(),D("0.006144"))
        self.assertIsNone(self.book.summary()["confirmed_usd"])
        self.reserve("y")
        self.book.settle("x",D("0.00158"))
        self.assertEqual(self.book.summary()["confirmed_usd"],D("0.00158"))

    def test_ambiguous_cannot_clear_by_estimate(self):
        self.reserve("x")
        self.book.record_response("x",dict(reason="timeout"))
        with self.assertRaises(ValueError):
            self.book.accept_estimate("x",owner="Jo")
    def test_unapproved_pass(self):
        self.approve("D1",list("abcdef"))
        for key in "abcdef":
            self.reserve(key)
            self.book.settle(key,D("0.001"))
        self.book.record_decision(self.permissions["D1"],"pass",gate_digest="d"*64,report_digest="f"*64,owner="Jo",approved=False)
        with self.assertRaises(ValueError):
            self.approve("D2",list("12345678"))

    def test_completed_count_not_permission(self):
        self.approve("D1", list("abcdef"))
        for name in "abcdef":
            self.reserve(name)
            self.book.settle(name,D("0.001"))
        with self.assertRaises(ValueError):
            self.approve("D2",list("12345678"))
        self.book.record_decision(self.permissions["D1"],"fail",gate_digest="d"*64,report_digest="f"*64,owner="Jo",approved=True)
        with self.assertRaises(ValueError):
            self.approve("D2",list("12345678"))

    def test_binding(self):
        self.approve("D1", list("abcdef"))
        for args in [("other","a"*64,"b"*64),("study","e"*64,"b"*64),
                     ("study","a"*64,"e"*64)]:
            with self.assertRaises(ValueError):
                budget.Ledger(*args)
        with self.assertRaises(ValueError):
            self.create()
        with self.assertRaises(ValueError):
            self.approve("D1", list("abcdef")[::-1])
        with self.assertRaises(ValueError):
            self.book.reserve("a",approval=self.permissions["D1"],request_digest="e"*64,
                              stage="D1",synthetic=True,inputs=20,outputs=20)
    def test_decimal_rounds_up_even_beyond_context_precision(self):
        self.reserve("x")
        self.book.settle("x",D("0.000001000000000000000000000000000001"))
        self.assertEqual(self.book.total(),D("0.000002"))

    def setUp(self):
        from rag_eval.phase4d_v1.budget import Ledger
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"ledger.db"
        redirect = patch.object(budget, "CANONICAL", self.path, create=True)
        redirect.start()
        self.addCleanup(redirect.stop)
        self.create()

    def create(self):
        self.book = budget.Ledger.initialize("study", "a"*64, "b"*64)
        self.ids = {}
        self.permissions = {}

    def approve(self, stage, names):
        self.ids[stage] = dict.fromkeys(names,"c"*64)
        self.permissions[stage] = self.book.approve(stage,self.ids[stage],owner="Jo")

    def reserve(self, name, **kwargs):
        stage = kwargs.get("stage","D1")
        if stage not in self.permissions:
            self.approve(stage, [name,"y","z","w","k","l"])
        self.book.reserve(name, approval=self.permissions[stage], request_digest="c"*64,
                          **(dict(stage="D1", inputs=2048, outputs=1024, synthetic=True) | kwargs))

    def test_controls(self):
        self.approve("smoke",["0","1","2"])
        self.approve("D1",["d"+str(i) for i in range(6)])
        for change in [dict(inputs=2049),dict(outputs=1025),dict(stage="D2"),
                       dict(stage="smoke",synthetic=False)]:
            with self.assertRaises(ValueError):
                self.reserve("0" if change.get("stage")=="smoke" else "d0", **change)
        for i in range(3):
            self.reserve(str(i),stage="smoke")
            self.book.settle(str(i), D("0.001"))
        with self.assertRaises(ValueError):
            self.reserve("4",stage="smoke")
        for i in range(6):
            self.reserve("d"+str(i))
            self.book.settle("d"+str(i),D("0.001"))
        with self.assertRaises(ValueError):
            self.reserve("7")
        self.assertEqual(self.book.total(),D("0.009"))

    def test_unknown(self):
        self.reserve("x")
        self.book.settle("x",None)
        reopened = type(self.book)("study","a"*64,"b"*64)
        self.assertEqual(reopened.total(),D("0.006144"))
        with self.assertRaises(ValueError):
            self.reserve("y")
        reopened.settle("x",D("0.0000001"))
        self.assertEqual(self.book.total(),D("0.000001"))
        with self.assertRaises(ValueError):
            self.reserve("x")

    def test_limit(self):
        for price, allowed in [("0.400000",True),("0.400001",False)]:
            budget.CANONICAL = self.path.with_name(price)
            self.create()
            self.approve("D1",["0","1","2","3","final","y"])
            for i in range(4):
                self.reserve(str(i),reserve_usd=D("0.4"))
                self.book.settle(str(i),D("0.4"))
            if allowed:
                self.reserve("final", reserve_usd=D(price))
                self.assertEqual(self.book.total(),D("2"))
            else:
                with self.assertRaises(ValueError):
                    self.reserve("final", reserve_usd=D(price))

    def test_race(self):
        self.approve("D1",["same","1","2","3","4","5"])
        def attempt(_):
            try:
                self.reserve("same")
                return 1
            except ValueError:
                return 0
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sum(pool.map(attempt,range(2))),1)

    def test_cannot_skip_stage_with_empty_book(self):
        with self.assertRaises(ValueError):
            self.reserve("a",stage="D2")

    def test_overrun_persisted_and_halts(self):
        self.reserve("a")
        self.book.settle("a",D("0.007"))
        self.assertEqual(self.book.total(),D("0.007"))
        with self.assertRaises(ValueError):
            self.reserve("b")
        self.assertEqual(self.book.summary()["overrun"],1)

    def test_29_scored_and_three_smoke(self):
        for stage,n,prior in [("smoke",3,()),("D1",6,()),("D2",8,("D1",)),
                              ("D3",15,("D1","D2"))]:
            if prior:
                self.book.record_decision(self.permissions[prior[-1]],"pass",gate_digest="d"*64,report_digest="f"*64,owner="Jo",approved=True)
            self.approve(stage,[stage+str(i) for i in range(n)])
            for i in range(n):
                key = stage + str(i)
                self.reserve(key,stage=stage)
                self.book.settle(key,D("0.006144"))
            with self.assertRaises(ValueError):
                self.reserve(stage+"extra",stage=stage)
        self.assertEqual(self.book.total(),D("0.196608"))
        self.assertEqual(self.book.summary()["experimental"],29)

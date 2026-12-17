import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from rag_eval.phase4d_v1 import budget,adapter
from test_4d_adapter import reply


class SmokeTests(unittest.TestCase):
    def test_partial_manifest_rejected(self):
        budget.CANONICAL = self.book.path.with_name("partial.db")
        self.book = budget.Ledger.initialize("other","a"*64,adapter.configuration())
        self.token = self.book.approve("smoke",{"paint":self.manifest["paint"]},owner="Pat")
        with self.assertRaises(ValueError):
            self.s.run(self.book,"paint",self.token,handler=self.transport)
        self.assertEqual(self.calls,[])

    def test_unreported_tier_cannot_be_assumed_standard(self):
        self.s.run(self.book,"paint",self.token,handler=self.transport)
        self.assertIsNone(self.book.summary()["estimated_usd"])
    def test_stage_token_cannot_release_live(self):
        with patch.object(self.s,"_LIVE_APPROVAL",self.token), patch.object(self.s,"os") as env:
            env.environ = {}
            try:
                with self.assertRaises(PermissionError):
                    self.s.run(self.book,"paint",self.token)
            except KeyError:
                self.fail("stage approval reached credential lookup")

    def test_case_release_and_missing_key(self):
        grant = budget.digest([self.token,"paint",self.manifest["paint"]])
        with patch.object(self.s,"_LIVE_APPROVAL",grant), patch.object(self.s,"os") as env:
            for other in ("door","maker"):
                with self.assertRaises(PermissionError):
                    self.s.run(self.book,other,self.token)
            for value in ("", "  ", None):
                env.environ = {} if value is None else {"OPENAI_API_KEY":value}
                try:
                    with self.assertRaisesRegex(RuntimeError,"credential"):
                        self.s.run(self.book,"paint",self.token)
                except PermissionError:
                    self.fail("case authorization disabled before presence check")
                self.assertFalse(self.book.total())

    def test_release_mock_transport_replay(self):
        grant = budget.digest([self.token,"paint",self.manifest["paint"]])
        mock_transport = httpx.MockTransport(self.transport)
        with patch.object(self.s,"_LIVE_APPROVAL",grant), patch.object(self.s,"os") as env, \
                patch.object(httpx,"HTTPTransport",return_value=mock_transport):
            env.environ = {"OPENAI_API_KEY":"invented-fixture-only"}
            try:
                self.s.run(self.book,"paint",self.token)
            except PermissionError:
                self.fail("case-specific authorization rejected")
            from decimal import Decimal
            self.book.settle("paint",Decimal("0.001"))
            with self.assertRaises(ValueError):
                self.s.run(self.book,"paint",self.token)
            with self.assertRaises(PermissionError):
                self.s.run(self.book,"door",self.token)
            self.assertEqual(len(self.calls),1)
            self.assertNotIn(b"invented-fixture-only",self.book.path.read_bytes())

    def test_service_tier(self):
        sent = []
        def transport(request):
            import json
            sent.append(json.loads(request.content).get("service_tier"))
            return httpx.Response(200,json=reply() | dict(service_tier="default"),
                                  headers={"x-request-id":"req_test"})
        self.s.run(self.book,"paint",self.token,handler=transport)
        self.assertEqual(sent,["default"])
        records = self.book.recover("paint")
        self.assertEqual(records["response"]["service_tier"],"default")
        self.assertEqual(records["terminal"]["service_tier"],"default")
        from decimal import Decimal
        self.assertEqual(self.book.summary()["estimated_usd"],Decimal("0.0006915"))

    def test_unexpected_tier_blocks_reconciliation(self):
        def priority(request):
            return httpx.Response(200,json=reply() | dict(service_tier="priority"),
                                  headers={"x-request-id":"req_test"})
        result = self.s.run(self.book,"paint",self.token,handler=priority)
        self.assertEqual(result.metadata.get("service_tier"),"priority")
        self.assertIsNone(self.book.summary()["estimated_usd"])
        with self.assertRaises(ValueError):
            self.book.accept_estimate("paint",owner="Pat")
    def setUp(self):
        from rag_eval.phase4d_v1 import smoke
        self.s = smoke
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        redirect = patch.object(budget,"CANONICAL",Path(tmp.name)/"book.db")
        redirect.start()
        self.addCleanup(redirect.stop)
        self.book = budget.Ledger.initialize("fixture","a"*64,adapter.configuration())
        self.manifest = smoke.manifest()
        self.token = self.book.approve("smoke",self.manifest,owner="Pat")
        self.calls = []

    def transport(self,request):
        self.calls.append(str(request.url))
        return httpx.Response(200,json=reply(),headers={"x-request-id":"req_test"})

    def test_disabled(self):
        with self.assertRaises(PermissionError):
            self.s.run(self.book,"paint",self.token)
        self.assertFalse(self.book.total())

    def test_fixed_cases(self):
        self.assertEqual(len(self.manifest),3)
        for case in ("D2","../../data","Invented research abstract"):
            with self.assertRaises(ValueError):
                self.s.run(self.book,case,self.token,handler=self.transport)
        with self.assertRaises(TypeError):
            self.s.run(self.book,"paint",self.token,handler=self.transport,question="custom")
        with self.assertRaises(ValueError):
            self.s.run(self.book,"paint","wrong",handler=self.transport)
        self.assertFalse(self.calls)
        self.assertFalse(self.book.total())

    def test_only_mocked_official_route(self):
        r = self.s.run(self.book,"paint",self.token,handler=self.transport)
        self.assertEqual(r.outcome.kind,"answer")
        self.assertEqual(self.calls,["https://api.openai.com/v1/chat/completions"])
        self.assertEqual(self.book.recover("paint")["terminal"]["request_id"],"req_test")

    def test_corruption(self):
        self.s.run(self.book,"paint",self.token,handler=self.transport)
        with self.book.transaction() as db:
            db.execute("UPDATE events SET value='{}' WHERE kind='response'")
        with self.assertRaises(ValueError):
            self.book.recover("paint")

    def test_interrupted_reservation(self):
        with patch.object(self.book,"_append",side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.s.run(self.book,"paint",self.token,handler=self.transport)
        self.assertEqual(self.book.total(),0)
        self.assertFalse(self.calls)

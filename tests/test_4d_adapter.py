import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import httpx
from rag_eval.phase4d_v1 import budget
from test_4d_contracts import ABSTAIN, answer
from test_4d_metrics import pair, reviewed
from rag_eval.phase4d_v1.metrics import score

MODEL = "gpt-5.4-mini-2026-03-17"


def reply():
    return dict(id="chatcmpl-123", model=MODEL, created=1000, object="chat.completion",
                choices=[dict(index=0,finish_reason="stop",message=dict(
                    role="assistant",content=answer(["P1"]),refusal=None))],
                usage=dict(prompt_tokens=400, completion_tokens=90,total_tokens=490,
                           prompt_tokens_details=dict(cached_tokens=20),
                           completion_tokens_details=dict(reasoning_tokens=40)))


class AdapterTests(TestCase):
    def test_scientific_input(self):
        self.passages = ("The median diffusion coefficient decreased after thermal cycling. " * 65,
                         "ΔG ≈ −8.1 kJ/mol. 温度依存性を測定した。")
        self.token = self.approve()
        try:
            result = self.respond(reply())
        except ValueError:
            self.fail("byte proxy rejected scientific fixture")
        self.assertEqual(result.metadata["encoding"],"o200k_base")
        self.assertTrue(500 < result.metadata["evidence_tokens"] <= 1250)
        self.assertGreater(result.metadata["estimate"],result.metadata["local_tokens"])

    def test_boundaries(self):
        self.api.check_limits(2048,1250,1024)
        for limits in [(2049,1250,1024),(2048,1251,1024),(2048,1250,1025)]:
            with self.assertRaises(ValueError):
                self.api.check_limits(*limits)

    def test_recover_invalid_output(self):
        self.token = self.approve()
        body = reply()
        body["choices"][0]["message"]["content"] = "{invalid"
        body["model"] = "substitute"
        self.respond(body)
        records = self.book.recover("one")
        self.assertEqual(records["response"]["content"],"{invalid")
        self.assertEqual(records["request"]["model"],MODEL)
        self.assertEqual(records["terminal"]["reason"],"invalid_metadata")
        with self.book.transaction() as db:
            db.execute("UPDATE attempts SET stage='D3'")
        with self.assertRaises(ValueError):
            self.book.recover("one")

    def test_crash_after_response(self):
        self.token = self.approve()
        with patch.object(self.api,"normalize",side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                self.respond(reply())
        records = self.book.recover("one")
        self.assertNotIn("terminal",records)
        self.assertEqual(records["response"]["content"],answer(["P1"]))
        self.assertEqual(self.book.summary()["pending"],1)
        self.assertEqual(records["response"].get("returned"),MODEL)
        self.assertEqual(records["response"]["reported"]["completion_tokens"],90)

    def test_malformed_error_envelope_does_not_log_unrelated_fields(self):
        self.token = self.approve()
        self.respond({"error":{"message":"do-not-persist","content":"do-not-persist"},
                      "private":"do-not-persist"})
        self.assertNotIn(b"do-not-persist",self.book.path.read_bytes())

    def test_failed_terminal_write_preserves_response(self):
        self.token = self.approve()
        with patch.object(self.book,"record_response",side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                self.respond(reply())
        self.assertEqual(self.book.recover("one")["response"]["content"],answer(["P1"]))
        self.assertEqual(self.book.summary()["pending"],1)
    def test_usage_discrepancy_preserved(self):
        body = reply()
        body["usage"]["prompt_tokens"] = 3000
        result,info = self.api.normalize(body,"req_1",("P1",))
        self.assertEqual(result.kind,"failed")
        self.assertEqual(info.get("reported_prompt"),3000)

    def test_wrong_wire_types(self):
        body = reply()
        body["choices"][0]["index"] = False
        self.assertEqual(self.api.normalize(body,"req_1",("P1",))[0].kind,"failed")

    def test_duplicate_envelope_keys(self):
        self.token = self.approve()
        r = self.send(lambda req:httpx.Response(200,content=b'{"id":"dup",'+
                      json.dumps(reply()).encode()[1:],headers={"x-request-id":"req_demo"}))
        self.assertEqual(r.outcome.kind,"failed")
        self.assertEqual(self.book.summary()["unknown"],1)

    def setUp(self):
        from rag_eval.phase4d_v1 import adapter
        self.api = adapter
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = patch.object(budget,"CANONICAL",Path(tmp.name)/"test.db")
        p.start()
        self.addCleanup(p.stop)
        self.book = budget.Ledger.initialize("fixture","a"*64,adapter.configuration())
        self.calls = []
        self.question = "What color?"
        self.passages = ("The tile is blue.",)

    def approve(self):
        return self.book.approve("smoke",{"one":self.api.request_digest(
            self.question,self.passages)},owner="Pat")

    def send(self, handler, **changes):
        def intercept(request):
            self.calls.append(request)
            self.assertEqual(self.book.summary()["pending"],1)
            return handler(request)
        return self.api.dispatch(self.book, **(dict(name="one", approval=self.token,
            stage="smoke", question=self.question, passages=self.passages,
            handler=intercept, synthetic=True) | changes))

    def respond(self, body, **changes):
        return self.send(lambda req:httpx.Response(200,json=body,
            headers={"x-request-id":"req_demo","set-cookie":"secret-test"}),**changes)

    def test_success(self):
        self.token = self.approve()
        result = self.respond(reply())
        self.assertEqual(result.outcome.kind,"answer")
        c,l = pair(1)
        self.assertEqual(score(reviewed([(c | dict(outcome=result.outcome),l)]))["G"],1)
        r = self.calls[0]
        self.assertEqual(r.url.path,"/v1/chat/completions")
        data = json.loads(r.content)
        self.assertEqual((data["model"],data["reasoning_effort"],data["n"],
                          data["max_completion_tokens"],data["stream"],data["store"]),
                         (MODEL,"low",1,1024,False,False))
        self.assertTrue(data["response_format"]["json_schema"]["strict"])
        self.assertTrue({"tools","temperature","seed"}.isdisjoint(data))
        self.assertEqual(r.extensions["timeout"]["read"],120)
        self.assertEqual((result.metadata["cached"],result.metadata["reasoning"]),(20,40))
        self.assertEqual(result.metadata["request_id"],"req_demo")
        self.assertNotIn(b"secret-test",self.book.path.read_bytes())
        self.assertNotIn(b"Bearer",self.book.path.read_bytes())
        with self.assertRaises(ValueError):
            self.respond(reply())
        self.assertEqual(len(self.calls),1)

    def test_abstention(self):
        self.token = self.approve()
        body = reply()
        body["choices"][0]["message"]["content"] = ABSTAIN
        self.assertEqual(self.respond(body).outcome.kind,"abstain")

    def test_bad_metadata(self):
        for mutation in [dict(model="replacement"),dict(usage=None),dict(id=""),
                         dict(usage=dict(total_tokens=3,prompt_tokens=1,completion_tokens=1)),
                         dict(usage=dict(total_tokens=2,prompt_tokens=1,completion_tokens=1,
                              completion_tokens_details=dict(reasoning_tokens=2))),
                         dict(usage=dict(total_tokens=2,prompt_tokens=1,completion_tokens=1,
                              prompt_tokens_details=dict(cached_tokens=2)))]:
            with self.subTest(mutation=mutation):
                self.assertEqual(self.api.normalize(reply() | mutation,"req_1",("P1",))[0].kind,"failed")
        for edit in ["refusal","length","bad_json","bad_id","missing_finish","no_request_id"]:
            body = reply()
            ch = body["choices"][0]
            if edit=="refusal":
                ch["message"]["refusal"]="declined"
            elif edit=="length":
                ch["finish_reason"]="length"
            elif edit=="missing_finish":
                del ch["finish_reason"]
            elif edit=="bad_json":
                ch["message"]["content"]="{"
            elif edit=="bad_id":
                ch["message"]["content"]=answer(["P8"])
            self.assertEqual(self.api.normalize(body,None if edit=="no_request_id" else "req_1",
                                                 ("P1",))[0].kind,"failed")

    def test_timeout(self):
        self.token = self.approve()
        def timeout(request):
            raise httpx.ReadTimeout("timeout", request=request)
        result = self.send(timeout)
        self.assertEqual(result.outcome.reason,"timeout")
        self.assertEqual(self.book.summary()["unknown"],1)
        self.assertEqual(len(self.calls),1)

    def test_restart_requires_reconciliation_then_blocks_replay(self):
        from decimal import Decimal
        fingerprint = self.api.request_digest(self.question,self.passages)
        self.token = self.book.approve("smoke",dict(one=fingerprint,two=fingerprint),owner="Pat")
        self.respond(reply())
        self.book = budget.Ledger(*self.book.identity)
        with self.assertRaises(ValueError):
            self.respond(reply(),name="two")
        self.book.settle("one",Decimal("0.001"))
        with self.assertRaises(ValueError):
            self.respond(reply())
        self.assertEqual(self.respond(reply(),name="two").outcome.kind,"answer")
        self.assertEqual(len(self.calls),2)

    def test_spent_before_transport(self):
        from decimal import Decimal
        fingerprint = self.api.request_digest(self.question,self.passages)
        self.token = self.book.approve("smoke",dict(one=fingerprint,two=fingerprint),owner="Pat")
        self.book.reserve("one",stage="smoke",approval=self.token,request_digest=fingerprint,
                          synthetic=True,inputs=1500,outputs=1024,reserve_usd=Decimal("2"))
        self.book.settle("one",Decimal("2"))
        with self.assertRaises(ValueError):
            self.respond(reply(),name="two")
        self.assertEqual(self.calls,[])

    def test_preflight(self):
        self.token = "missing"
        with self.assertRaises(ValueError):
            self.respond(reply())
        self.token = self.approve()
        for change in [dict(question="modified"),dict(passages=("z",)*6),
                       dict(passages=("🚀"*1000,)),dict(synthetic=False),
                       dict(question="x"*4000)]:
            with self.assertRaises(ValueError):
                self.respond(reply(),**change)
        with patch.object(self.api,"MODEL","other"):
            with self.assertRaises(ValueError):
                self.respond(reply())
        self.assertEqual(self.calls,[])
        self.assertFalse(self.book.total())

    def check_http(self, code):
        self.token = self.approve()
        r = self.send(lambda req:httpx.Response(code,headers={"location":"https://example.invalid"},
                                                json={"error":{"message":"ignored"}}))
        self.assertEqual(r.outcome.kind,"failed")
        self.assertEqual(r.metadata["http"],code)
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.book.summary()["unknown"],1)

    def test_429(self):
        self.check_http(429)

    def test_500(self):
        self.check_http(500)

    def test_redirect(self):
        self.check_http(307)

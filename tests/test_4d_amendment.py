import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from rag_eval.phase4d_v1 import amendment as a, budget, adapter


class Amendment(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        p = patch.object(budget,"CANONICAL",self.root/"sim.db")
        p.start()
        self.addCleanup(p.stop)
        self.book = budget.Ledger.initialize(a.CAMPAIGN,a.ORIGIN,adapter.configuration())
        wire = {"x":1}
        self.h = budget.digest(wire)
        token = self.book.approve("smoke",{i:self.h for i in "abc"},owner="test")
        for name in "abc":
            self.book.reserve(name,stage="smoke",approval=token,request_digest=self.h,
                              synthetic=True,inputs=1,outputs=1024,wire=wire)
            self.book.capture(name,b'{}',dict(http=200,request_id="sim"),1)
            self.book.record_response(name,dict(service_tier="default",prompt=1,output=1,reason="",http=200))
            self.book.accept_estimate(name,owner="test")
        self.plan={s:{s+str(i):self.h for i in range(budget.CAPS[s])} for s in ("D1","D2","D3")}
        with self.book.transaction() as db:
            smoke=a.smoke_digest(db)
        self.folder=self.root/"approved-v3"
        self.folder.mkdir()
        self.path=self.folder/"approval.json"
        files={}
        for f in a.ARTIFACTS:
            (self.folder/f).write_bytes(f.encode())
            files[f]=a.sha256(f.encode()).hexdigest()
        self.record=dict(identity=list(self.book.identity),approved=True,owner="test",
                         smoke=smoke,files=files,manifests={s:budget.digest(list(m.items()))
                         for s,m in self.plan.items()})
        pin=patch.object(a,"PIN",None)
        pin.start()
        self.addCleanup(pin.stop)
        self.pin()

    def pin(self):
        self.path.write_bytes(json.dumps(self.record).encode())
        a.PIN=a.sha256(self.path.read_bytes()).hexdigest()

    def release(self):
        return self.book.approve("D1",self.plan["D1"],owner="test")

    def reserve(self,token,**kw):
        self.book.reserve("D10",stage="D1",approval=token,request_digest=self.h,
                          synthetic=True,inputs=2,outputs=1024,wire={"x":1},**kw)

    def test_absent(self):
        a.PIN=None
        with self.assertRaises(ValueError):self.release()
        self.pin()
        self.path.unlink()
        with self.assertRaises(ValueError):self.release()

    def test_conflicting_owner_fields(self):
        self.path.write_bytes(b'{"approved":false,'+self.path.read_bytes()[1:])
        a.PIN=a.sha256(self.path.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):self.release()

    def test_new_pin_cannot_reuse_release(self):
        token=self.release()
        path=self.folder/"criteria.json"
        path.write_bytes(b"replacement")
        self.record["files"][path.name]=a.sha256(path.read_bytes()).hexdigest()
        self.pin()
        with self.assertRaises(ValueError):self.reserve(token)

    def test_retained_approval_integrity(self):
        before=self.book.recover("a")
        token=self.release()
        self.reserve(token)
        self.assertEqual(self.book.recover("a"),before)
        self.assertEqual(self.book.recover("D10")["request"],{"x":1})

    def test_wrong_bindings(self):
        for field in ("smoke","owner","approved","identity","files","manifests"):
            original=self.record[field]
            self.record[field]=False
            self.pin()
            with self.assertRaises(ValueError):self.release()
            self.record[field]=original
        for i in range(3):
            self.record["identity"][i]="bad"
            self.pin()
            with self.assertRaises(ValueError):self.release()
            self.record["identity"][i]=self.book.identity[i]

    def test_conflict_and_stale(self):
        token=self.release()
        self.path.write_bytes(self.path.read_bytes()+b" ")
        with self.assertRaises(ValueError):self.reserve(token)
        self.pin()
        other=self.folder/"conflict.json"
        other.touch()
        with self.assertRaises(ValueError):self.reserve(token)
        other.unlink()
        for f in a.ARTIFACTS:
            path=self.folder/f
            path.write_bytes(b"drift")
            with self.assertRaises(ValueError):self.reserve(token)
            path.write_bytes(f.encode())
        with self.book.transaction() as db:
            db.execute("UPDATE events SET checksum='broken' WHERE id='a'")
        with self.assertRaises(ValueError):self.reserve(token)
        self.assertEqual(self.book.summary()["experimental"],0)

    def test_caps_and_replay(self):
        with self.assertRaises(ValueError):
            self.book.approve("D1",dict(reversed(list(self.plan["D1"].items()))),owner="test")
        token=self.release()
        with self.assertRaises(ValueError):self.reserve(token,reserve_usd=budget.Decimal("0.006145"))
        self.reserve(token)
        with self.assertRaises(ValueError):self.reserve(token)
        self.assertEqual(self.book.total(),budget.Decimal("0.024576"))
        self.assertEqual((budget.LIMIT,sum(budget.CAPS.values()),budget.CAPS["smoke"]),(2000000,32,3))
        with self.book.transaction() as db:
            self.assertEqual(a.smoke_digest(db),self.record["smoke"])

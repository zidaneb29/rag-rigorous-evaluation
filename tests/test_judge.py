"""No external provider or production ledger is needed."""
import json
import unittest
from unittest.mock import patch

import run_judge as judge
import test_4d_amendment as fixtures
from test_4d_adapter import reply


class JudgeAccounting(unittest.TestCase):
    pin = fixtures.Amendment.pin

    def setUp(self):
        fixtures.Amendment.setUp(self)
        with self.book.transaction() as db:
            self.enterContext(patch.object(judge.api, "SMOKE", judge.amendment.smoke_digest(db)))
            for i in range(9):
                stage = "portfolio-fixed" if i < 6 else "portfolio-demo"
                db.execute("INSERT INTO attempts(id,stage,state,reserved) VALUES(?,?,'estimated',6144)",
                           (str(i),stage))
        self.mock = self.enterContext(patch.object(judge.api, "supervise"))
        self.enterContext(patch.object(judge.api, "seal", return_value="opaque"))
        self.wire = judge.adapter._wire("What color?", ("Blue.",))

    def test_one_reservation_and_replay_rejection(self):
        body = dict(reply(), service_tier="default")
        body["choices"][0]["message"]["content"] = '{"statements":["Blue."]}'
        self.mock.return_value = 200, "req-test", json.dumps(body)
        result = judge.send(self.book, "dummy", 0, self.wire)
        self.assertEqual(result["statements"], ["Blue."])
        self.assertRaises(ValueError, judge.send, self.book, "dummy", 0, self.wire)
        self.assertEqual(self.mock.call_count, 1)
        self.assertEqual(str(self.book.total()), "0.079872")

    def test_timeout_stops_next_call(self):
        self.mock.side_effect = TimeoutError
        for i in (0,1):
            self.assertRaises(ValueError, judge.send, self.book, "dummy", i, self.wire)
        self.assertEqual(self.mock.call_count, 1)
        with self.book.transaction() as db:
            self.assertEqual(db.execute("SELECT state,reserved FROM attempts WHERE stage=?",
                                        (judge.STAGE,)).fetchall(), [("unknown",6144)])

    def test_no_release_beyond_cap(self):
        self.assertRaises(ValueError, judge.send, self.book, "dummy", 15, self.wire)
        self.mock.assert_not_called()

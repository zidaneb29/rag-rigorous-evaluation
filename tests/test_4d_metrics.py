import unittest
from hypothesis import given, strategies as st
from hashlib import sha256

from test_4d_contracts import ABSTAIN, answer
from rag_eval.phase4d_v1.status import classify


def pair(i, *, positive=True, context="S", ids=("P1",), support="supported",
         links=("supporting",), conflict=False, failed=False):
    raw = answer(ids) if ids is not None else ABSTAIN
    outcome = classify(raw, ("P1",), http=200, finish="stop", complete=not failed, choices=1)
    key = str(i)
    case = dict(id=key, positive=positive, context=context, outcome=outcome,
                units=(("color",),) if positive else (), seconds=2.0)
    quality = "failed" if outcome.kind == "failed" else (
        "abstained" if ids is None else "correct")
    label = dict(id=key, digest=sha256(raw.encode()).hexdigest(), reviewer="Jo",
                 quality=quality, conflict=conflict,
                 matched=("color",) if quality == "correct" else (),
                 claims=() if ids is None else (dict(index=0, atoms=((0, 4, support),),
                     links=tuple((j, cid, links[j]) for j, cid in enumerate(ids))),))
    return case, label


def reviewed(pairs):
    from rag_eval.phase4d_v1.review import join
    return join([c for c, _ in pairs], [l for _, l in reversed(pairs)])


class MetricsTests(unittest.TestCase):
    @given(st.lists(st.booleans(), min_size=1, max_size=12))
    def test_known_success_counts(self, flags):
        from rag_eval.phase4d_v1.metrics import score
        pairs = [pair(i, ids=("P1",) if flag else None) for i,flag in enumerate(flags)]
        m = score(reviewed(pairs))
        self.assertEqual(m["grounded"], flags.count(True)/len(flags))
        self.assertEqual(m, score(reviewed(pairs[::-1])))
        for numerator, denominator in m["ratios"].values():
            self.assertTrue(0 <= numerator <= denominator)

    def test_refuse_partial_review_before_reporting(self):
        from rag_eval.phase4d_v1.metrics import score
        rows = reviewed([pair(1),pair(2)])
        with self.assertRaises(ValueError):
            score(rows[:1])

    def test_partial_and_invalid_atom_alignment(self):
        from rag_eval.phase4d_v1.metrics import score
        c,l = pair(1)
        c["units"] = (("color","size"),)
        l["quality"] = "partial"
        self.assertEqual(score(reviewed([(c,l)]))["completeness"],0.5)
        l["claims"][0]["atoms"] *= 2
        with self.assertRaises(ValueError):
            reviewed([(c,l)])

    def test_inconsistent_conflict(self):
        c,l = pair(1, ids=None)
        with self.assertRaises(ValueError):
            reviewed([(c,l | dict(conflict=True))])

    def test_single_link_cannot_be_joint(self):
        with self.assertRaises(ValueError):
            reviewed([pair(1,links=("joint",))])

    def test_unkeyed_and_blank_failed_claim(self):
        from rag_eval.phase4d_v1.review import join
        c,l = pair(1)
        raw = answer(["P1"]).replace("Blue", "")
        c["outcome"] = classify(raw, ("P1",), http=200, finish="stop", complete=True, choices=1)
        l.update(digest=sha256(raw.encode()).hexdigest(), quality="failed", matched=())
        l["claims"][0].update(atoms=(),links=((0,"P1","unsupported"),))
        try:
            self.assertEqual(len(join([c],[l])),1)
        except ValueError:
            self.fail("A failed blank claim must retain its links without invented spans")

    def test_abstention_cannot_match_units(self):
        c,l = pair(1,ids=None)
        with self.assertRaises(ValueError):
            reviewed([(c,l | dict(matched=("color",)))])

    def test_evidence_key_and_raw_fixture(self):
        from rag_eval.phase4d_v1.metrics import score
        rows = stage(12,10,3)
        m = score(rows)
        self.assertEqual((m["G"],m["false_abstention"],m["appropriate"]),(10,2/12,1))
        self.assertEqual(m.get("review_coverage"),1)
        self.assertEqual(m.get("latency_p95"),2)

    def test_join(self):
        from rag_eval.phase4d_v1.review import join
        c, l = pair(1)
        claim = l["claims"][0]
        for labels in [[], [l,l], [l | dict(id="2")], [l | dict(digest="stale")],
                       [l | dict(claims=())], [l | dict(reviewer=" ")],
                       [l | dict(claims=(claim | dict(links=()),))],
                       [l | dict(claims=(claim | dict(atoms=()),))],
                       [l | dict(claims=(claim | dict(index=1),))]]:
            with self.assertRaises(ValueError):
                join([c], labels)

    def test_invalid_citations(self):
        from rag_eval.phase4d_v1.metrics import score
        m = score(reviewed([pair(1, ids=("P1","P1","PX"),
                                 links=("supporting","supporting","invalid"))]))
        self.assertEqual((m["precision"], m["raw_precision"], m["duplicates"]),
                         (1/2, 1/3, 1/3))
        self.assertEqual((m["failed"], m["G"], m["invalid"]), (1,0,0.5))

    def test_denominators(self):
        from rag_eval.phase4d_v1.metrics import score
        m = score(reviewed([pair(1,ids=None), pair(2,ids=None,context="I"),
                            pair(3,ids=None,context="I",positive=False,failed=True)]))
        self.assertEqual((m["appropriate"],m["false_abstention"],m["grounded"]),(0.5,1,0))
        self.assertIsNone(m["precision"])
        self.assertIsNone(score([])["grounded"])

    def test_semantic_errors(self):
        from rag_eval.phase4d_v1.metrics import score
        m = score(reviewed([pair(1,support="unsupported"),pair(2,conflict=True),
                            pair(3,support="uncertain"),pair(4,context="I"),
                            pair(5,links=("uncertain",)),pair(6)]))
        self.assertEqual((m["G"],m["unsafe"],m["support"],m["precision"]),(1,1,4/6,5/6))


def stage(n, good, negatives):
    return reviewed([pair(i, ids=("P1",) if i < good else None) for i in range(n)]
                    + [pair(i+n, positive=False, context="I", ids=None) for i in range(negatives)])


class GateTests(unittest.TestCase):
    def test_unresolved_context_does_not_prove_sufficiency(self):
        from rag_eval.phase4d_v1.gates import decide
        rows = reviewed([pair(i) if i < 4 else pair(i, ids=None, context="U", positive=i<6)
                         for i in range(8)])
        self.assertEqual(decide("D2",rows,prior=("D1",),authorized=True,
            design=True, operational=True,projected_usd=1),"blocked")

    def test_boundaries(self):
        from rag_eval.phase4d_v1.gates import decide
        for name,n,k,b,prior in [("D1",4,4,2,()),("D2",6,5,2,("D1",)),
                                 ("D3",12,10,3,("D1","D2"))]:
            def gate(rows, **kw):
                return decide(name,rows,**(dict(prior=prior, authorized=True,
                    design=True, operational=True, projected_usd=4) | kw))
            rows = stage(n,k,b)
            self.assertEqual(gate(rows),"pass")
            self.assertEqual(gate(stage(n,k-1,b)),"fail")
            for arg in [dict(design=False),dict(authorized=False),dict(operational=False),
                        dict(projected_usd=11),dict(prior=("D3",))]:
                self.assertEqual(gate(rows,**arg),"blocked")
            self.assertEqual(gate(rows[:-1]),"blocked")

    def test_historical_floor(self):
        from rag_eval.phase4d_v1.gates import decide
        for k in (3,4):
            rows = reviewed([pair(i) if i<k else pair(i,ids=None,context="I",positive=i<6)
                             for i in range(8)])
            self.assertEqual(decide("D2",rows,prior=("D1",),authorized=True,
                design=True,operational=True,projected_usd=2),"pass" if k==4 else "blocked")

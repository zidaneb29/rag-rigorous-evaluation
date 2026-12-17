import unittest
from hypothesis import given, strategies as st


def pool():
    return [(str(i), str(i), "f"+str(i), i//2 if i < 12 else 6) for i in range(15)]


class SamplingTests(unittest.TestCase):
    @given(st.permutations(pool()), st.sets(st.sampled_from(["1","3","10","14"])))
    def test_exclusion_is_order_independent(self, data, excluded):
        from rag_eval.phase4d_v1.sampling import match
        result = match(data, excluded=excluded, complete=True)
        self.assertEqual(result, match(pool(), excluded=excluded, complete=True))
        self.assertEqual(result.shortfall, len(excluded))
        self.assertFalse(excluded.intersection(result.questions))

    def test_reassignment(self):
        from rag_eval.phase4d_v1.sampling import match
        data = pool() + [("extra", "14", "f14", 0)]
        for order in (data, data[::-1]):
            r = match(order, excluded=set(), complete=True)
            self.assertEqual(r.tier,"A")
            self.assertEqual(set(r.questions),set(map(str,range(15))))

    def test_shortfall(self):
        from rag_eval.phase4d_v1.sampling import match
        with self.assertRaises(ValueError):
            match(pool(), excluded=set(), complete=False)
        r = match(pool(), excluded={"0","f1"}, complete=True)
        self.assertEqual((r.tier,r.shortfall,r.questions),(None,2,()))
        self.assertEqual(r.capacity[0],0)

    def test_fallback(self):
        from rag_eval.phase4d_v1.sampling import match
        data = pool()
        data[0] = ("0","0","f0",2)
        self.assertEqual(match(data,excluded=set(),complete=True).tier,"B")
        data[0] = ("0","1","f1",2)
        self.assertEqual(match(data,excluded=set(),complete=True).tier,"C")

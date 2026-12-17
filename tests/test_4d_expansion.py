import unittest
from hashlib import sha256
from hypothesis import given, strategies as st
from rag_eval.phase4d_v1 import expansion as e


class Expansion(unittest.TestCase):
    @given(st.permutations(list("abcdefg")))
    def test_partition(self, ids):
        active, reserve = e.partition(ids, {"a"}, {"b"}, [{"papers":["c","d"]}], 1)
        order = sorted("efg", key=lambda x: sha256(("4404|expand|"+x).encode()).digest())
        self.assertEqual((active,reserve),(order[:-1],order[-1:]))

    def test_stop_before_extra(self):
        calls = []
        def fetch(i):
            calls.append(i)
            return [(i,i,min(6,int(i)//2))]
        result = e.screen([],list(map(str,range(18))),set(),fetch)
        self.assertEqual(len(calls),15)
        self.assertEqual(result,{"A":15})
        with self.assertRaises(ValueError):
            e.screen([],["a"],{"a"},fetch)
        self.assertEqual(len(calls),15)

    def test_no_promotion(self):
        pooled = [(str(i),str(i),0 if i<12 else 6) for i in range(15)]
        self.assertEqual(e.screen(pooled,[],set(),None),dict(A=5,B=15,C=15))
        self.assertEqual(e.screen([],[],set(),None),dict(A=0,B=0,C=0))

    def test_mapping(self):
        from types import SimpleNamespace as Obj
        chunks = [Obj(id=str(i),text="prefix",paragraph_id=str(i//2)) for i in range(3)]
        gold = Obj(sets=[{"0"},{"1"}],status="eligible",
                   annotations=[{"answer_type":"yes_no"}])
        self.assertEqual(e.reference(gold,chunks),("yes_no",[chunks[2]]))
        gold.sets = [{"unknown"}]
        with self.assertRaises(ValueError):
            e.reference(gold,chunks)

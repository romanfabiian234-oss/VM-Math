import unittest

from experiments.typed_quantities.generate import generate
from experiments.typed_quantities.surface_mix import transform
from typed_quantity_corpus import compile_pairs,validate_pair


class TypedSurfaceTests(unittest.TestCase):
    def test_same_answer_and_visible_roles_after_reordering(self):
        q=list(generate("train"))[4]
        for i in range(6):
            p={"id":q["id"],"variants":[transform(x,i) for x in q["variants"]]}
            a,b=validate_pair(p)
            self.assertEqual((a["answer"],b["answer"]),tuple(x["answer"] for x in q["variants"]))
            self.assertEqual([x[0] for x in a["plan"]],[x[0] for x in q["variants"][0]["plan"]])
            self.assertEqual([x[0] for x in b["plan"]],[x[0] for x in q["variants"][1]["plan"]])
            self.assertEqual(len(compile_pairs([p],[])),2)


if __name__=="__main__":
    unittest.main()

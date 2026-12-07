import unittest
from itertools import product
from random import Random
from pronto_horn import run
from pronto_sat import prove,satisfiable
from pronto_models import models
from pronto_models_probe import controls


class ProntoTest(unittest.TestCase):
    def test_competing_known_statuses(self):
        for body,q,want in controls(98391,72):
            self.assertEqual(prove(body,q).status,want)

    def test_sat_tables_match_tiny_explicit_worlds(self):
        r=Random(81814)
        for _ in range(200):
            n=r.randrange(2,7)
            cs=tuple(frozenset(r.choice((-1,1))*r.randrange(1,n+1) for _ in range(r.randrange(4)))
                     for _ in range(r.randrange(2,10)))
            ref=any(all(any(bits[abs(z)-1]==(z>0) for z in c) for c in cs)
                    for bits in product((False,True),repeat=n))
            self.assertEqual(satisfiable(cs)[0],ref)
            self.assertEqual(bool(models(cs,n)),ref)

    def test_horn_differs_on_contraposition(self):
        body='Every cat is small. Ada is not small.'
        query='Prove: Ada is not a cat.'
        self.assertEqual(prove(body,query).status,'proved')
        self.assertEqual(run(body,query).status,'unresolved')

    def test_oxford_named_clauses_preserve_scope(self):
        from pronto_oxford import parse_ground
        c='Ada is a cat, Bea is a dog, and Ada is not large.'
        self.assertEqual(prove(c,'Prove: Ada is a cat and Ada is not large.',ground_parser=parse_ground).status,'proved')
        self.assertEqual(prove(c,'Prove: Bea is a cat.',ground_parser=parse_ground).status,'undetermined')
        self.assertEqual(prove(c.replace(', and Ada',', Ada'),'Prove: Ada is a cat.',
                               ground_parser=parse_ground).status,'unsupported')

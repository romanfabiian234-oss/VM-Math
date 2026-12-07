import unittest
from learned_proof import panels,symbolic
from proof_agenda import agenda
from proof_witness import replay


class ProofAgendaTest(unittest.TestCase):
    def test_uses_same_fact_twice_without_a_spurious_degree(self):
        rules=((0,0,1),(1,None,2))
        decision=agenda({0},rules,{2})
        self.assertEqual(decision.ordered_rule_indices,(0,1))
        self.assertTrue(replay({0},rules,{2},decision.ordered_rule_indices))

    def test_generated_and_orphans(self):
        for n,fs,rs in panels(101881,'noisy',100):
            gold=symbolic(n,fs,rs)
            for i in range(0,n,5):
                self.assertEqual(agenda(fs,rs,{i}).status=='proved',i in gold)

import unittest
from natlang_atoms import candidates
from natlang_fact_model import fixtures
from natlang_sequence import encode,symbolic


class NatLangModelsTest(unittest.TestCase):
    def test_surface_pair_is_only_candidate(self):
        p=candidates('Erin might be blue but Mina is red.')
        self.assertIn(('erin','blue'),p)
        self.assertIn(('mina','blue'),p)
        self.assertEqual(symbolic('Erin might be blue.',('erin','blue')),
                         ['@entity','might','be','@attr','.'])

    def test_vocab_is_never_updated_at_inference(self):
        show=list(fixtures(11315,40,'train'))
        x,y,p,v=encode(show)
        held=list(fixtures(84117,40,'far'))
        a,b,c,w=encode(held,v)
        self.assertEqual(v,w)
        self.assertEqual(a.shape[1],x.shape[1])
        self.assertEqual(len(a),sum(map(len,c)))
        self.assertIn(1,a)

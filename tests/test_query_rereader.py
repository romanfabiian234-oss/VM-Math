import unittest
import torch
from learned_query_rereader import QueryRereader


class Rereader(unittest.TestCase):
    def test_query_scope_does_not_treat_decimal_as_sentence_boundary(self):
        v=["<pad>","<unk>","<question>","1","2",".","?","what","is","left","!","mary","has"]
        n=QueryRereader(v,"query")
        choices=torch.tensor([[2,11,12,3,5,4,5,7,8,9,6],[2,7,8,3,5,4,6,0,0,0,0]])
        result=n.scope_tokens(choices)
        self.assertEqual(result[0,:5].tolist(),[2,7,8,9,6])
        self.assertTrue(torch.equal(choices[1],result[1]))

    def test_modes_start_with_identical_logits(self):
        v=["<pad>","<unk>","<question>","1","2",".","?","what","is","left","!","mary","has"]
        a=QueryRereader(v,"whole").eval()
        b=QueryRereader(v,"query").eval()
        b.load_state_dict(a.state_dict())
        t=torch.tensor([[2,11,12,3,5,7,8,9,6]])
        p=torch.tensor([[3]])
        m=torch.ones_like(p,dtype=torch.bool)
        with torch.no_grad():
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a(t,p,m,2),b(t,p,m,2),strict=True)))

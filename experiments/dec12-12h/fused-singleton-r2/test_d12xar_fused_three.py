"""Pure synthetic CPU tests; no archives, training records or custom kernels."""
import unittest
import itertools
import numpy as np
import torch
from torch import nn
from torch.nn.functional import gelu, log_softmax
from d12xar_fused_three import FusedThree, guarded_first, MARGIN


class Net(nn.Module):
    """Minimal replica of the trusted inference layout. No keys are loaded."""
    def __init__(self):
        super().__init__()
        self.nodes = nn.Linear(57,48)
        self.doc = nn.Linear(38,48)
        self.links = nn.Linear(43,48)
        self.goal = nn.Linear(48,24)
        self.first = nn.Linear(48,48,bias=False)
        self.second = nn.Linear(48,48,bias=False)
        self.norm = nn.LayerNorm(48)
        self.out = nn.Linear(48,8)
        self.dropout = nn.Dropout(.2)
        self.dimension = nn.Linear(32,1,bias=False)
        self.register_buffer('reverse', torch.tensor([0,4,2,5,1,3,6,7]))
        self.arm = 'detach'

    def forward(self, d, x, r, typed, maps):
        pairs = list(itertools.combinations(range(3),2))
        i,j = zip(*(pairs+[(b,a) for a,b in pairs]))
        v = self.nodes(x)
        g = self.doc(d)
        h = self.links(r)+g[:,None,:]+self.first(v)[:,i]+self.second(v)[:,j]
        a,b = self.out(self.dropout(gelu(self.norm(h)))).chunk(2,dim=1)
        op,flag = ((a+b[:,:,self.reverse])*.5).split((6,2),-1)
        p,u,f,t = maps
        base = (log_softmax(op,-1)[:,p,u]+log_softmax(flag,-1)[:,p,f]).sum(2)
        return base+self.goal(g)[:,t]+self.dimension(typed).squeeze(-1)


def incidence(n):
    table = {p:i for i,p in enumerate(itertools.combinations(range(n),2))}
    rows = []
    for i,j,k in itertools.permutations(range(n),3):
        for u,v in itertools.product(range(4),range(6)):
            def label(a,b,op,direct):
                if a>b:
                    a,b = b,a
                    op = {1:4,4:1,3:5,5:3}.get(op,op)
                return table[a,b],op,direct
            z = [label(i,j,u,1), label(i,k,v,0), label(j,k,v,0)]
            rows.append((*zip(*z),6*u+v))
    return tuple(torch.tensor(a,dtype=torch.long) for a in zip(*rows))


def standard(z):
    return (z-z.mean())/max(z.std(),1e-9)


class TestFusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(8521)
        cls.nets = tuple(Net().eval() for _ in range(3))
        cls.maps = incidence(3)
        cls.fused = FusedThree(cls.nets,cls.maps)

    @torch.inference_mode()
    def test_reference(self):
        for _ in range(24):
            x = (torch.randn(1,38), torch.randn(1,3,57),
                 torch.randn(1,6,43), torch.randint(2,(1,144,32)).float())
            a = torch.stack([m(*x,self.maps) for m in self.nets]).double().mean(0)[0].numpy()
            b = self.fused.centered_input(*x)
            self.assertLess(np.max(np.abs(standard(a)-standard(b))),5e-5)
            self.assertGreater(abs((b-a).mean()),1)  # not absolute logits

    def test_geometry(self):
        with self.assertRaises(ValueError):
            FusedThree(self.nets,incidence(4))
        with self.assertRaises(ValueError):
            FusedThree(self.nets,(torch.zeros_like(self.maps[0]), *self.maps[1:]))
        with self.assertRaises(ValueError):
            self.fused.centered_input(*(torch.zeros(a) for a in
                ((1,38),(1,4,57),(1,12,43),(1,576,32))))
        with self.assertRaises(ValueError):
            FusedThree((*self.nets[:2],Net().train()),self.maps)

    def test_first(self):
        legal = np.arange(144)%3!=0
        called = []
        def reference():
            called.append(True)
            return np.zeros(144)  # tie: first legal wins
        for gap in (0.,np.nextafter(MARGIN,0.),MARGIN,np.nextafter(MARGIN,1.),.1):
            z = np.full(144,-2.)
            z[~legal] = 100.
            z[-1],z[-2] = 0.,-gap
            want = gap<=MARGIN
            self.assertEqual(guarded_first(z,legal,reference),(1 if want else 143,want))
        self.assertEqual(len(called),3)
        self.assertEqual(guarded_first(z,np.arange(144)==1,reference),(1,False))

    def test_refusals(self):
        z = np.ones(144)
        legal = np.ones(144,bool)
        for scores,mask in ((z,~legal),(z,z),(z[:-1],legal),(z.astype(np.float32),legal),
                            (z*np.nan,legal),(z*np.inf,legal),(z,legal[:-1])):
            with self.assertRaises(ValueError):
                guarded_first(scores,mask,lambda:z)
        with self.assertRaises(ValueError):
            guarded_first(z,legal,lambda:z*np.inf)

    def test_not_four(self):
        # A legal n4 path selects only three of six unordered pairs.
        # Removing log-normalizers can change a pair of path rankings.
        p,o,f,_ = incidence(4)
        a,b = 0,24  # (0,1,2) vs (0,1,3), same operations
        logits = torch.zeros(6,6,dtype=torch.float64)
        logits[1,0] = .5  # pair 02 favors path a's chosen op
        logits[1,1] = 10  # rival op on this same pair
        score = lambda z: z[p,o].sum(1)
        self.assertGreater(score(logits)[a],score(logits)[b])
        self.assertLess(score(log_softmax(logits,-1))[a],score(log_softmax(logits,-1))[b])


if __name__=='__main__':
    unittest.main()


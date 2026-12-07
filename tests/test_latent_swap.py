import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from latent_swap import Memory,episodes,VALUES

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class LatentSwapTest(unittest.TestCase):
    def test_exact_episodes_and_pad(self):
        a,b,c,d,y=episodes(15,4,(3,5),(1,2))
        for ids,addr,touch,active,gold in zip(a,b,c,d,y,strict=True):
            m=ids.clone()
            for step,valid in enumerate(active):
                if valid:m=m[addr[step]]
            self.assertTrue(torch.equal(m,gold))
            self.assertTrue(torch.equal(ids==VALUES,gold==VALUES))

    def test_hard_guard_preserves_unaddressed_hidden_values(self):
        a,b,c,d,y=episodes(83,4,(5,),(1,))
        m=Memory(True)
        h=m.table(a)
        out=m.step(h,b[:,0],c[:,0],d[:,0],a!=VALUES)
        self.assertTrue(torch.equal(out[~c[:,0]],h[~c[:,0]]))

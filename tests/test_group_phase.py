import unittest
try:
    import torch
    from group_phase import Phase, benchmark, tree_eval
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "optional PyTorch CPU dependency")
class GroupPhaseTests(unittest.TestCase):
    def test_opaque_symbols_change_identity_and_known_answer(self):
        op,a,b,y,train,table,meta=benchmark(17)
        identity=(table[0]==torch.arange(17)).all(1).nonzero().flatten()
        self.assertEqual(len(identity),1)
        self.assertNotEqual(int(identity[0]),0)
        self.assertTrue((y==table[op.long(),a,b]).all())
        self.assertEqual(meta["held"], int((~train).sum()))

    def test_no_group_leak(self):
        for p in (17,31,61):
            _,_,_,_,mask,_,_=benchmark(p)
            split=mask.reshape(2,p,p)
            self.assertTrue((split[0]==split[1]).all())
            self.assertTrue((split[0]==split[0].T).all())
            self.assertTrue(split.any(0).any(0).all())
            self.assertTrue((~split).any())

    def test_ideal_prototypes_and_deep_routes(self):
        n=17
        _,_,_,_,_,table,_=benchmark(n)
        identity=int((table[0]==torch.arange(n)).all(1).nonzero().flatten()[0])
        gen=next(i for i in range(n) if i!=identity)
        order=[identity]
        for _ in range(1,n): order.append(int(table[0,order[-1],gen]))
        m=Phase(n,1)
        with torch.no_grad():
            m.angle[order,0]=torch.arange(n)*6.283185307179586/n
            for route in ("greedy","latent","latent-project2"):
                self.assertEqual(tree_eval(m,table,6,route)["correct"],512)


if __name__=="__main__": unittest.main()

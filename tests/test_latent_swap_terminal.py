import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from latent_swap import VALUES,episodes
    from latent_swap_terminal import final_before_projection

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class TerminalCaptureTest(unittest.TestCase):
    def test_each_length_and_zero_steps(self):
        class Exact:
            def table(self,a):
                return torch.nn.functional.one_hot(a,VALUES+1).float()
            def step(self,h,b,c,d,valid):
                return torch.gather(h,1,b[:,:,None].expand(-1,-1,VALUES+1))
            def read(self,h):
                return h[:,:,:VALUES]
        data=episodes(2481,12,(5,7),(0,1,4,7))
        self.assertEqual(final_before_projection(Exact(),data,1)["exact_episode"],12)

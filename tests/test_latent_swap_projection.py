import unittest
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from latent_swap import Memory,episodes,VALUES
    from latent_swap_projection import certificate,replay

@unittest.skipIf(torch is None,"optional CPU torch dependency")
class ProjectionTest(unittest.TestCase):
    def test_untrained_table_not_certified(self):
        torch.manual_seed(84)
        c=certificate(Memory(True))
        self.assertEqual(c["swap_total"],VALUES**2)
        self.assertFalse(c["project_every_step_induction"])

    def test_replay_dimensions(self):
        data=episodes(6,4,(3,5),(4,))
        self.assertEqual(replay(Memory(False).eval(),data,1)["total"],4)

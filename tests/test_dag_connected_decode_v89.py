from itertools import product
from random import Random
from unittest import TestCase

from audit_grounded_dag_v79 import connected
from neural_dag_connected_decode_v89 import connected_best


class ConnectedDecode(TestCase):
    def test_matches_exhaustive(self):
        rng=Random(8901)
        for _ in range(100):
            actions=[]
            for t in range(4):
                refs=[('raw',0),('raw',1)]+[('step',i) for i in range(t)]
                actions.append([(rng.randint(-12,0),('add',rng.choice(refs),rng.choice(refs))) for _ in range(6)])
            logs=[(rng.randint(-5,0),rng.randint(-5,0)) for t in range(4)]
            expected=[]
            for d in (2,3,4):
                for path in product(*actions[:d]):
                    p=tuple(a for _,a in path)
                    if connected(p):
                        s=sum(x for x,_ in path)+sum(logs[t][int(t+1==d)] for t in range(d))
                        expected.append((-s,p))
            pred=connected_best(actions,logs,(2,3,4))
            self.assertEqual((-pred.log_score,pred.path) if pred else None,min(expected) if expected else None)

    def test_fail_closed(self):
        a=(('sub',('raw',0),('step',0)))
        with self.assertRaises(ValueError):connected_best([[(0,a)],[(0,a)]],[(0,0),(0,0)],(2,))
        self.assertIsNone(connected_best([[],[]],[(0,0),(0,0)],(2,)))

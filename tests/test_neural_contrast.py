import unittest
import torch

from learned_trace_planner import MENTIONS,batch
from neural_contrast_corpus import pairs,reorder,unseen_group
from train_factor_planner import Factor,Packed,measure_pairs


class NeuralContrast(unittest.TestCase):
    def setUp(self):
        self.v=[""]*6+["mike","jake","sarah","maria","john","anna",
                      "emma","paul","james","lisa","jenny","jack","tickets","take"]

    def test_no_training_structure_leakage(self):
        data,audit=pairs(self.v,36,True,4017)
        self.assertEqual(len(data),36)
        for first,last in data:
            self.assertFalse(unseen_group(first[2]))
            self.assertFalse(unseen_group(last[2]))
            self.assertFalse(unseen_group(reorder(last[2])))
            self.assertEqual(first[1],last[1])
        self.assertGreater(audit["distractor"],0)

    def test_reference_reordering_maps_the_two_slots(self):
        t=[(0,(0,),(2,)),(1,(1,),(3,)),(1,(MENTIONS,),(MENTIONS+1,))]
        r=reorder(t)
        self.assertEqual(r,[t[1],t[0],(1,(MENTIONS+1,),(MENTIONS,))])
        self.assertEqual(reorder(r),t)

    def test_encoder_no_other_row_padding_dependency(self):
        data,_=pairs(self.v,20,False,605733)
        rows=[case for pair in data for case in pair]
        idx=max(range(len(rows)),key=lambda j:len(rows[j][0]))
        short=min(range(len(rows)),key=lambda j:len(rows[j][0]))
        mixed=batch(rows,[short,idx])
        solo=batch(rows,[short])
        for cls in (Packed,Factor):
            t=cls(len(self.v),d=24)
            t.eval()
            with torch.no_grad():
                a=t(*mixed[:3],4)
                b=t(*solo[:3],4)
            for x,y in zip(a,b):
                self.assertTrue(torch.allclose(x[0],y[0],atol=5e-6,rtol=5e-5))
        m=measure_pairs(t,data)
        self.assertEqual((m["pairs"],m["rows"]),(20,40))

    def test_planner_digit_operator_mapping(self):
        from fractions import Fraction as Q
        from pathlib import Path
        from audit_neural_plan_execution import arithmetic,calc
        net=arithmetic(Path("checkpoints/neural-digit37-pairs.npz"))
        self.assertEqual(calc(net,0,Q(9),Q(4)),13)
        self.assertEqual(calc(net,1,Q(9),Q(4)),5)
        self.assertEqual(calc(net,2,Q(9),Q(4)),36)
        self.assertIsNone(calc(net,3,Q(9),Q(4)))
        self.assertIsNone(calc(net,2,Q(90),Q(40)))

    def test_wide_neural_moves_and_batch_parity(self):
        from fractions import Fraction as Q
        from pathlib import Path
        import numpy as np
        from audit_neural_plan_execution import arithmetic,calc
        from learned_division_selector import Ranker
        from batched_neural_math import step_all
        root=Path("checkpoints")
        net=arithmetic(root/"neural-digit37-pairs.npz")
        chooser=Ranker()
        with np.load(root/"neural-division-select37.npz",allow_pickle=False) as z:
            chooser.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
        raw=[(0,999,1),(1,897,16),(2,53,37),(3,10000,100),
             (3,52,3),(1,4,7),(2,100,100),(2,0,100)]
        cases=[(k,Q(a),Q(b)) for k,a,b in raw]
        with torch.no_grad():
            self.assertEqual(step_all(net,chooser,cases),
                             [calc(net,k,a,b,chooser,wide=True) for k,a,b in cases])
            self.assertEqual(step_all(net,chooser,cases),[1000,881,1961,100,None,None,10000,0])

    def test_reference_constants_do_not_rewrite_old_labels(self):
        from fractions import Fraction as Q
        from neural_trace_corpus import annotation,Unresolved
        p="Mira took 5 hours and Lea took 29 minutes."
        a="<<5*60=300>> #### 300"
        with self.assertRaises(Unresolved):
            annotation(p,a)
        slots,trace=annotation(p,a,constants=(Q(60),))
        self.assertEqual(len(slots),2)
        self.assertEqual((trace[0].left_slots,trace[0].right_slots,trace[0].result),((0,),(2,),300))
        q="Mira read three books and returned 2."
        s,t=annotation(q,"<<3-2=1>> #### 1",word_numbers=True)
        self.assertEqual((len(s),t[0].result),(2,1))

    def test_query_scope_keeps_decimal_dot_inside_number(self):
        from learned_goal_focus import GoalFocus
        v=['<pad>','.','?','a','2','5','x']
        model=GoalFocus(v)
        views=model.scope(torch.tensor([[3,4,1,5,1,6,2],[3,4,1,5,6,2,0],[3,4,1,0,0,0,0]]))
        self.assertEqual(views.int().tolist(),[[0,0,0,0,0,1,1],[0,1,1,1,1,1,0],[1,1,1,0,0,0,0]])
        plain=GoalFocus(v,False)
        self.assertEqual(plain.scope(torch.tensor([[3,4,1,0,0,0,0]])).int().tolist(),[[1,1,1,0,0,0,0]])

    def test_arithmetic_cache_does_not_change_a_result(self):
        from fractions import Fraction as Q
        from pathlib import Path
        import numpy as np
        from audit_neural_plan_execution import arithmetic
        from batched_neural_math import replay_all
        from learned_division_selector import Ranker
        root=Path("checkpoints")
        frozen=arithmetic(root/"neural-digit37-pairs.npz")
        division=Ranker()
        with np.load(root/"neural-division-select37.npz",allow_pickle=False) as f:
            division.load_state_dict({"score.weight":torch.from_numpy(f["score.weight"].copy())})
        plan=[[(2,0,1),(3,18,1),(4,0,0)]]*2
        evidence=[(Q(29),Q(100))]*2
        truth=replay_all(plan,evidence,(),18,frozen,division)
        cache={}
        self.assertEqual(replay_all(plan,evidence,(),18,frozen,division,cache=cache),truth)
        self.assertEqual(replay_all(plan,evidence,(),18,frozen,division,cache=cache),truth)
        self.assertEqual(truth,[("finished",29),("finished",29)])

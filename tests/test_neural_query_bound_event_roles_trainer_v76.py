"""V76 raw question boundary and matched auxiliary gradients."""
import unittest
import torch

from neural_query_bound_event_roles_v76 import Model,collate
from train_neural_query_bound_event_roles_v76 import query_mask_receipt,role_losses,score_row


class QueryRoleTrainerTests(unittest.TestCase):
    def test_reject_outside_question_even_with_good_labels(self):
        bad=dict(prompt="There are 3 crates. Use the approved choice. How many?",
                 question="Use the approved choice. How many?",goal_role=0)
        with self.assertRaisesRegex(ValueError,"outside raw question mask"):
            query_mask_receipt([bad],require_entire_query=True)
        good=dict(bad,prompt="There are 3 crates. Using approved choice, how many?",
                  question="Using approved choice, how many?")
        self.assertEqual(query_mask_receipt([good],require_entire_query=True)["distinct_visible_questions"],1)
        with self.assertRaisesRegex(ValueError,"carries two"):
            query_mask_receipt([good,dict(good,goal_role=1)])

    def test_both_arms_have_live_role_supervision_and_matching_initialization(self):
        raw=dict(prefix_value=25,operation="add",prefix_is_left=True,depth=2,event_roles=[-1,-1,0,1,2])
        rows=[dict(raw,prompt=f"The cart began at 20 and took 5. It kept 6, declined 7, planned 8. Which {word} total follows?",
                   goal_role=k,final_number_index=2+k) for k,word in enumerate(("kept","declined","planned"))]
        x,y=collate(rows,arm="full",supervised=True)
        self.assertNotIn("goal_role",x)
        self.assertNotIn("event_roles",x)
        states=[]
        for arm in ("active","detached"):
            torch.manual_seed(37);model=Model(arm);z=model(**x)
            role,stats,goal,gstats=role_losses(rows,z,x["num_mask"],y)
            self.assertEqual(stats["labeled_candidates"],9)
            self.assertEqual(gstats["labeled_rows"],3)
            grad=torch.autograd.grad((role+goal)*.25,(z["event_role_logits"],z["goal_role_logits"]))
            self.assertTrue(all(bool(g.abs().sum()>0) for g in grad))
            self.assertIn("goal_role_logits",score_row(model,rows[0])["scores"])
            states.append(model.state_dict())
        self.assertTrue(all(torch.equal(states[0][k],states[1][k]) for k in states[0]))


if __name__=="__main__":
    unittest.main()

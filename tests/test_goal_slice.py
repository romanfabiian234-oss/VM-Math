import unittest

from goal_slice import (backward, chosen, closure, essential, fact_antichains,
                        features, learn, make, productive, replay, sharing_case,
                        witness)


class GoalSlice(unittest.TestCase):
    def test_hidden_sign_and_unproductive_lures(self):
        for i in range(12):
            c = make(i, ("chain", "fork", "braid")[i % 3], 5, 12)
            seen = closure(c.facts,c.rules)
            self.assertEqual(len(set(c.query) & seen), abs(c.sign))
            p,cost = productive(c)
            self.assertGreater(cost,0)
            self.assertEqual(p,essential(c))
            self.assertLessEqual(p,backward(c))

    def test_witness_requires_available_premise(self):
        c = make(8,"braid",5,12)
        need = essential(c)
        goal = c.query[0]
        certificate = witness(need,c.rules,goal)
        self.assertTrue(replay(need,c.rules,goal,certificate))
        self.assertFalse(replay(tuple(need)[1:],c.rules,goal,certificate))
        self.assertFalse(replay(need,c.rules,goal,(-1,)))
        self.assertFalse(replay(need,c.rules,c.query[1],certificate))

    def test_nonlocal_overlap_and_truncation(self):
        c = sharing_case(916,4,10)
        self.assertFalse(essential(c))
        self.assertNotIn(c.query[0],fact_antichains(c,3,1)[0])
        got,_ = fact_antichains(c,3,2)
        self.assertEqual(set(got),{c.query[0]})
        self.assertEqual(len(got[c.query[0]]),3)

    def test_stable_training_and_ties(self):
        samples = [make(i,"fork",3,8) for i in range(9)]
        c = samples[0]
        self.assertEqual(features(c).shape,(len(c.facts),8))
        self.assertEqual(learn(samples,42,(0,1,2)).tolist(),
                         learn(samples,42,(0,1,2)).tolist())
        self.assertEqual(chosen(c,[0]*len(c.facts),3),tuple(sorted(c.facts)[:3]))

    def test_focus_matches_full_on_camouflage(self):
        from goal_slice import camouflage, focused_closure, Theory
        for i in range(18):
            raw = make(i,"braid",8,16)
            c = camouflage(raw,1000+i,4)
            gold = closure(raw.facts,raw.rules) & set(c.query)
            actual, visits, kept = focused_closure(c)
            self.assertEqual(actual,gold)
            self.assertGreaterEqual(visits,len(c.rules)+kept)
            self.assertLess(kept,len(c.rules))
        unit = Theory((), (((),0),((0,0),1),((8,),8)), (1,8), 1)
        self.assertEqual(focused_closure(unit)[0],{1})

    def test_indexed_both_polarities_conflict(self):
        from goal_index import GroundIndex
        index=GroundIndex([3],[((),6),((3,),1),((6,),2),((7,),8),((8,),7)])
        self.assertEqual(index.answer()[0],{1,2,3,6})
        self.assertEqual(index.answer((1,2,8))[0],{1,2})
        self.assertEqual(index.answer((7,8))[0],set())

    def test_lazy_non_head_variable_and_repeated_binding(self):
        from goal_lazy import LazyGround
        from proofwriter_owa import Atom, Rule, V
        p=Atom("p",("a",))
        answer=Atom("global",("b",))
        same=Atom("edge",("a","a"))
        different=Atom("edge",("a","b"))
        absent=Atom("global",("b",),False)
        rules=[Rule((Atom("p",(V,)),),answer),
               Rule((Atom("p",(V,)),),Atom("edge",(V,V)))]
        candidate=LazyGround((p,),rules,(answer,same,different,absent))
        self.assertEqual(candidate.answer((answer,same,different,absent))[0],
                         {answer,same})

    def test_adaptive_dispatch_and_ground_parity(self):
        from goal_lazy import exact_auto
        from proofwriter_owa import Atom, Rule, V
        facts=tuple(Atom("a",(str(i),)) for i in range(16))
        q=Atom("b",("3",))
        qr=Atom("b",("3",),False)
        x=Atom("global",("0",))
        extra=Rule((Atom("a",(V,)),),x)
        rule=Rule((Atom("a",(V,)),),Atom("b",(V,)))
        self.assertEqual(exact_auto(facts,(rule,extra),(q,qr)),({q},"lazy"))
        active=Rule((x,),q)
        self.assertEqual(exact_auto(facts,(rule,extra,active),(q,qr)),({q},"full"))

    def test_budgeted_fallback(self):
        from goal_lazy import exact_budgeted
        from proofwriter_owa import Atom, Rule, V
        facts=tuple(Atom("r0",(str(i),)) for i in range(32))
        rules=[Rule((Atom(f"r{i}",(V,)),),Atom(f"r{i+1}",(V,))) for i in range(8)]
        goal=Atom("r8",("1",))
        self.assertEqual(exact_budgeted(facts,rules,(goal,)),({goal},"lazy"))
        summary=Atom("global",("1",))
        rules.append(Rule((Atom("r8",(V,)),),summary))
        self.assertEqual(exact_budgeted(facts,rules,(summary,)),({summary},"cap-to-full"))

"""No archive, model, or problem records required."""
from itertools import product
import unittest
import d12xar_attachment_core as C
import d12xar_attachment_dims_core as D
import d12xar_attachment_annex as X
import d12xar_attachment_guard as G
import d12xar_attachment_cancel as Z

def atlas(x,steps):
    a=C.Attachments(x,steps)
    words=tuple(a.assignments())
    systems=[D.systems(len(x),a.ops,seq)for seq in words]
    return words,[D.compatibility(len(x),systems,i)[0]for i in range(len(words))]


class TestAttachments(unittest.TestCase):
    def test_optional_slots(self):
        # A prior register matches a physical number. Only the prior
        # register can be used if every recorded step must be live.
        y=C.Attachments((2,3,5),((2,0,3,5),(5,2,3,15)))
        self.assertEqual(y.options[2],(2,3))
        self.assertEqual(y.possible[2],(3,))
        self.assertEqual(y.count,1)
        self.assertEqual(y.facts()['forced_from_multiple'],1)
        self.assertEqual(C.Attachments(y.x,y.steps,once=True).count,0)

    def test_reuse_changes_theorem(self):
        x=(5,5,3)
        op=((5,0,5,10),)
        a=C.Attachments(x,op)
        b=C.Attachments(x,op,once=True)
        self.assertEqual((a.count,b.count),(4,2))
        self.assertEqual(C.classify(a)['terminal'],'value_nonnegative')
        self.assertEqual(C.classify(b)['terminal'],'same_polynomial')

    def test_no_vacuity(self):
        x=(2,3,5)
        for steps in (((2,0,4,6),),((2,0,3,5),(2,2,3,6))):
            a=C.Attachments(x,steps)
            self.assertEqual((a.count,a.facts()),(0,{}))
            self.assertEqual(C.classify(a)['terminal'],'no_graph')

    def test_explicit_bruteforce(self):
        for x in ((1,1,1),(0,0,0),(1,2,2),(2,3,5)):
            for k in (0,1,2):
                t=C.op(x[1],k,x[0])
                steps=((x[1],k,x[0],t),(t,0,x[0],t+x[0]),(t+x[0],0,t,2*t+x[0]))
                for once in (False,True):
                    a=C.Attachments(x,steps,once=once)
                    valid=[s for s in product(*a.options) if {3,4}<=set(s) and
                           (not once or len(s)==len(set(s)))]
                    self.assertEqual(tuple(valid),tuple(a.assignments()))
                    self.assertEqual(len(valid),a.count)
                    for i,row in enumerate(a.possible):
                        self.assertEqual(set(row),{s[i] for s in valid})

    def test_goal_only(self):
        # a*c vs b*c: dimensions unrestricted on input. Observing
        # the result exponent may disambiguate if a,b differ in type.
        words,masks=atlas((2,2,3),((2,2,3,6),))
        self.assertEqual(words,((0,2),(1,2)))
        self.assertEqual(masks,[(3,3,1,1),(3,3,2,2)])

    def test_stage_only(self):
        # (a/b)*b vs (a/c)*c: same final dimension; distinct exact
        # functions, since b|a need not agree with c|a.
        words,masks=atlas((12,3,3),((12,3,3,4),(4,2,3,12)))
        i=words.index((0,1,3,1));j=words.index((0,2,3,2))
        self.assertTrue(masks[i][2]>>j&1)
        self.assertEqual(masks[i][3],1<<i)
        self.assertEqual(C.execute((6,2,4),(3,2),words[i])[0],6)
        self.assertIsNone(C.execute((6,2,4),(3,2),words[j])[0])

    def test_even_all_stages_fail(self):
        # a-b and b-a demand identical units when a,b have
        # different identities. A known constant zero is not polymorphic.
        words,masks=atlas((5,5,3),((5,1,5,0),(0,0,3,3)))
        i=words.index((0,1,3,2));j=words.index((1,0,3,2))
        self.assertTrue(masks[i][3]>>j&1)
        self.assertTrue(masks[j][3]>>i&1)
        self.assertEqual([C.execute((7,5,3),(1,0),words[t])[0]for t in (i,j)],[5,1])
        # One-way inclusion: a-b+c requires all equal; a-a+c only a=c.
        k=words.index((0,0,3,2))
        self.assertTrue(masks[i][3]>>k&1)
        self.assertFalse(masks[k][3]>>i&1)

    def test_unsaturated_warning(self):
        # (a*a)+b requires 2*unit(a)=unit(b). If b alone were
        # supplied as exponent one, a rational completion could not
        # be realized by integers. Such a partial input is out of scope.
        rows,_=D.systems(3,(2,0),(0,0,3,1))
        self.assertEqual(rows,((2,-1,0),))
        self.assertTrue(all(v[1]%2==0 for v in D.integer_columns(3,rows)))

    def test_signed_guards(self):
        self.assertEqual(sum(r['total']for r in X.regression().values()),37875)
        self.assertEqual(G.regression(),2401)
        self.assertEqual(Z.regression(),dict(guarded_calls=7203,unconditional_counterexamples=338))

    def test_malformed(self):
        for x,s in (((True,2,4),((1,2,2,2),)),((3,2,1),((3,3,2,1),)),
                    ((0,0,1),((0,3,0,0),)),((1,2,3),((2,True,1,1),))):
            with self.assertRaises(ValueError):C.Attachments(x,s)
        for s in ((0,1,0,2),(0,1,4,1),(0,1,3,True)):
            with self.assertRaises(ValueError):D.systems(3,(0,1),s)

if __name__=='__main__':unittest.main()

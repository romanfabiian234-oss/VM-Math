import itertools,random,unittest
from bucket_audit import audit

class AuditTests(unittest.TestCase):
    def test_alias_sets(self):
        r=(('same',('add','sub')),('same',('sub',)),('other',('mul',)))
        self.assertEqual(audit(r,('add','sub','mul'))['oracle_correct'],3)
        self.assertEqual(audit(r,('add','sub','mul'))['zero_conflict_rows'],3)
    def test_pairwise_is_not_global(self):
        r=tuple(('same',x) for x in [('add','sub'),('sub','mul'),('add','mul')])
        a=audit(r,('add','sub','mul'))
        self.assertEqual((a['oracle_correct'],a['zero_conflict_rows'],a['pairwise_disjoint_label_pairs']),(2,0,0))
    def test_typed_signatures(self):
        a=audit(((True,('add',)),(1,('sub',))),('add','sub'))
        self.assertEqual((a['buckets'],a['oracle_correct']),(2,2))
    def test_invalid(self):
        bad=[((),('add',)),((('x',()),),('add',)),((('x',('mul',)),),('add',)),((('x',('add',)),),('add','add')),((([],('add',)),),('add',))]
        for r,a in bad:
            with self.assertRaises(ValueError):audit(r,a)
    def test_exhaustive_shared_decisions(self):
        rng=random.Random(2107);actions=('add','sub','mul')
        options=[x for n in (1,2,3) for x in itertools.combinations(actions,n)]
        for _ in range(120):
            rows=tuple((rng.randrange(3),rng.choice(options)) for j in range(8))
            keys=sorted({k for k,v in rows});best=safe=0
            for choice in itertools.product(actions,repeat=len(keys)):
                policy=dict(zip(keys,choice));best=max(best,sum(policy[k] in y for k,y in rows))
            for choice in itertools.product((None,*actions),repeat=len(keys)):
                policy=dict(zip(keys,choice))
                if all(policy[k] is None or policy[k] in y for k,y in rows):safe=max(safe,sum(policy[k] is not None for k,y in rows))
            a=audit(rows,actions)
            self.assertEqual((a['oracle_correct'],a['zero_conflict_rows']),(best,safe))
    def test_refinement(self):
        coarse=(('same',('add',)),('same',('sub',)))
        fine=(('first',('add',)),('second',('sub',)))
        self.assertLess(audit(coarse,('add','sub'))['oracle_correct'],audit(fine,('add','sub'))['oracle_correct'])
if __name__=='__main__':unittest.main()

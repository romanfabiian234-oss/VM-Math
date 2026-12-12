"""Run with standard unittest alongside the three pinned sibling packages."""
import unittest
from itertools import product
import d12xar_resolve_plan_v2 as R
from dataclasses import replace
from unittest.mock import patch
import d12xar_ordered_code as Q
import d12xar_ordered_five as F
A=(0,1,2,0,0);B=(1,0,2,0,0);D=(0,1,2,0,1)
M=(0,1,2,2,3);V=(0,2,1,3,2)
N=('main','window','period')
def rows(v,u=('one',)*3):return tuple(zip(N,v,u))
def call(observations,plans,*,evidence=None,unit='one'):
    return R.solve(observations,N,'target',unit,(('always',plans),),evidence=evidence)
class Test(unittest.TestCase):
    def test_signed_catalog(self):
        for x in product((-3,-1,0,1,2),repeat=3):
            z=rows(x)
            for g,_ in Q.book():
                y=Q.answer(g[0],x);result=call(z,g)
                self.assertEqual(result.status,'undefined'if y==Q.U else'solved')
                self.assertEqual(result.answer,None if y==Q.U else y)
    def test_goal_not_last(self):
        z=rows((6,3,1))+(('decoy',10000,'cent'),)
        self.assertEqual(call(z[::-1],(A,B)).answer,10)
        self.assertEqual(call(z+z[:1],(A,)).status,'duplicate_binding')
        self.assertEqual(call(z[1:],(A,)).status,'missing_reference')
        self.assertEqual(call(z+(('target',1,'one'),),(A,)).status,'goal_conflict')
    def test_canonical_before_exactness(self):
        t=('apple','minute','minute')
        x=rows((6,4,3),t)
        self.assertEqual(call(x,(M,V),unit='apple').status,'ambiguous')
        self.assertEqual(call(x,(M,),unit='apple').answer,8)
        self.assertEqual(call(x,(V,),unit='apple').answer,8)
        z=rows((2,6,3),t)
        self.assertEqual(call(z,(M,V),unit='apple').status,'ambiguous')
        self.assertEqual(call(z,(M,),unit='apple').answer,4)
        self.assertEqual(call(z,(V,),unit='apple').status,'undefined')
        z1=rows((24,2,1),('apple','hour','hour'))
        z2=rows((24,120,60),t)
        self.assertEqual(call(z1,(M,),unit='apple'),call(z2,(M,),unit='apple'))
        self.assertEqual(call(z1,(V,),unit='apple').status,'undefined')
        self.assertEqual(call(z1,(V,),unit='apple'),call(z2,(V,),unit='apple'))
    def test_units(self):
        d=rows((3,4,5),('apple','apple','pear'))
        self.assertEqual(call(d,(A,),unit='apple').status,'incompatible_units')
        self.assertEqual(call(rows((3,4,5),('one',None,'one')),(A,)).status,'unknown_unit')
        z=rows((1,5,6),('dollar','cent','cent'))
        r=call(z,(A,),unit='dollar')
        self.assertEqual((r.status,r.answer,r.canonical),('inexact_display',None,111))
    def test_branch(self):
        menu=(('lt',(A,)),('gt',(D,)))
        def pick(u,b):return R.solve(u,N,'target','minute',b,compare=('main','window'))
        units=('hour','minute','minute')
        z=rows((1,60,20),units)
        self.assertEqual(pick(z,menu).status,'missing_branch')
        self.assertEqual(pick(z,menu+(('eq',(A,)),)).answer,140)
        self.assertEqual(pick(rows((1,59,20),units),menu).answer,99)
        self.assertEqual(pick(rows((1,61,20),units),menu).answer,141)
        self.assertEqual(pick(rows((1,59,20),('hour','one','minute')),menu).status,'guard_unit_mismatch')
    def test_explicit_observations(self):
        z=rows((2,6,3));a=tuple(Q.answer(M,x)for x in Q.POSITIVE);b=tuple(map(F.encode,a))
        def decode(tag='always',word=a,mode='raw',names=N,goal='target',candidates=(M,V)):
            trials=tuple(None if v is None else R.Trial(rows(x),tag,v)for v,x in zip(word,Q.POSITIVE,strict=True))
            e=R.Evidence(names,goal,'one',None,tag,mode,1,trials,True)
            return call(z,candidates,evidence=e)
        self.assertEqual(call(z,(M,V)).status,'ambiguous')
        self.assertEqual(decode().answer,4)
        self.assertEqual(decode(word=(None,)*9).status,'unsupported_evidence')
        self.assertEqual(decode(word=b,mode='symbol').answer,4)
        self.assertEqual(decode(word=(9999,)+a[1:]).answer,4)
        self.assertEqual(decode(candidates=(V,)).status,'inconsistent_evidence')
        for x in (decode(names=N[::-1]),decode(goal='other'),decode(tag='eq')):
            self.assertEqual(x.status,'evidence_scope_mismatch')
        # A coherent but incorrect source can select the wrong plan.
        self.assertEqual(decode(word=tuple(Q.answer(V,x)for x in Q.POSITIVE)).status,'undefined')
    def test_consistent_numbers_do_not_certify_branch(self):
        w=('minute',)*3
        z=rows((2,6,3),w);g=N[:2]
        a=tuple(Q.answer(M,x)for x in Q.POSITIVE)
        t=tuple(R.Trial(rows(x,w),'lt',v)for x,v in zip(Q.POSITIVE,a))
        e=R.Evidence(N,'target','minute',g,'lt','raw',0,t,True)
        def read(ev):return R.solve(z,N,'target','minute',(('lt',(M,V)),),compare=g,evidence=ev)
        self.assertEqual(Q.decode(a)[0],'unique')
        # On the original input 2<6. Not true at every rotated probe.
        with patch.object(Q,'decode',side_effect=AssertionError('untrusted observations')):
            self.assertEqual(read(e).status,'evidence_scope_mismatch')
            self.assertEqual(read(replace(e,same_function=False)).status,'unsupported_evidence')
            self.assertEqual(read(replace(e,trials=(replace(t[0],branch=None),)+t[1:])).status,'unsupported_evidence')
            self.assertEqual(read((N,'target','lt','raw',0,a)).status,'unsupported_evidence')
        subset=tuple(row if x[0]<x[1]else None for row,x in zip(t,Q.POSITIVE))
        self.assertIsNotNone(read(replace(e,trials=subset)).decoded)
    def test_external_guard_uses_recorded_scale(self):
        w=('minute',)*3
        z=rows((2,6,3),w)+(('threshold',1,'hour'),)
        g=('main','threshold')
        t=tuple(R.Trial(rows(x,w)+(('threshold',60,'minute'),),'lt',Q.answer(M,x))for x in Q.POSITIVE)
        e=R.Evidence(N,'target','minute',g,'lt','raw',0,t,True)
        def read(ev):return R.solve(z,N,'target','minute',(('lt',(M,V)),),compare=g,evidence=ev)
        self.assertEqual(read(e).answer,4)
        def changed(extra):
            return replace(e,trials=(replace(t[0],rows=rows(Q.POSITIVE[0],w)+extra),)+t[1:])
        self.assertEqual(read(changed(())).status,'unsupported_evidence')
        self.assertEqual(read(changed((('threshold',61,'minute'),))).status,'evidence_scope_mismatch')
        self.assertEqual(read(changed((('threshold',60,'cent'),))).status,'evidence_scope_mismatch')
        self.assertEqual(read(replace(e,base_output='hour')).status,'evidence_scope_mismatch')
    def test_malformed(self):
        for z in (rows((1,True,3)),rows((1,2,3),('one','second','one')),list(rows((1,2,3)))):
            with self.assertRaises(ValueError):call(z,(A,))
        for p in ((0,0,1,2,3),(0,1,2,True,2),list(A)):
            with self.assertRaises(ValueError):call(rows((1,2,3)),(p,))
if __name__=='__main__':unittest.main()


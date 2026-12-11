"""Exact independent check of named goals under ablated manually stated premises."""
import argparse,collections,json
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from linear_goal import solve,verify

def solve_checked(n,E,q):
    c=solve(n,E,q)
    if not verify(n,E,q,c):raise ValueError('invalid independently checked proof')
    return c
def main():
    p=argparse.ArgumentParser()
    for k in ('test_cert','dev_cert','out'):p.add_argument('--'+k.replace('_','-'),dest=k,type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    test={x['row']:x for x in json.loads(a.test_cert.read_text())['rows']}
    dev={x['row']:x for x in json.loads(a.dev_cert.read_text())['rows']}
    scope={
      ('test',4):(2,[({0:F('1.2')},360)],{0:1},0),
      ('test',25):(3,[({0:-1,1:1},20),({0:F('-1.4'),1:1},0)],{1:1},1),
      ('test',44):(2,[({0:F('.8')},24)],{0:1},0),
      ('test',139):(4,[({0:F('-1/10'),1:1},0),({0:F('-1/5'),2:1},0),({1:1,2:1},1)],{0:1},2),
      ('test',161):(2,[({0:F('.7')},2)],{0:1},0),
      ('dev',127):(4,[({0:1},250),({0:F('-.9'),1:1},0),({1:F('-.88'),2:1},0)],{2:1},2),
      ('dev',146):(2,[({0:F('.2')-F('.1')},3*(F('.1')-F('.05')))],{0:1},0),
      ('dev',186):(2,[({0:F('.68')*F('.52')},53040)],{0:1},0),
    }
    out=[]
    for (kind,i),(n,eq,q,drop) in scope.items():
        base=solve_checked(n,eq,q)
        ref=(test[i]['exact'] if kind=='test' else dev[i]['certified_answer'])
        assert base.answer==F(ref)
        # The extra declared free nuisance variable must not affect projected uniqueness.
        irrelevant=solve_checked(n+1,eq+[({n:1},77)],q)
        assert irrelevant.answer==base.answer
        reduced=solve_checked(n,[x for k,x in enumerate(eq) if k!=drop],q)
        assert reduced.status=='underdetermined' and len(reduced.samples)==2
        wrong=F(test[i]['author_option_number'] if kind=='test' else dev[i]['official_value'])
        contradicted=None
        if wrong!=base.answer:
            contradicted=solve_checked(n,eq+[(q,wrong)],q).status
            assert contradicted=='inconsistent'
        out.append(dict(split=kind,row=i,answer=str(base.answer),with_irrelevant_fact=irrelevant.status,
                        pivotal_premise_removed=reduced.status,wrong_author_choice_as_assumption=contradicted))
    assert test[162]['status']=='underdetermined'
    pct={1:F(5,6)}; eq=[({0:1},120)]
    w=solve_checked(3,eq,pct);assert w.status=='underdetermined'
    answers=[solve_checked(3,eq+[({1:1},v)],pct).answer for v in (70,84)]
    assert answers==[F(175,3),F(70)]
    atomic(a.out,dict(route='verified_typed_premise_audit',n=len(out),rows=out,
      underspecified=dict(row=162,status=w.status,answers_when_independently_supplemented=[str(x) for x in answers]),
      caveat='Manually compiled relations and authored ablations; this does not evaluate text-to-plan accuracy. Not a new solver.'))
if __name__=='__main__':main()

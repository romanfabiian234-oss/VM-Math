"""Independent finite world enumeration versus analytic typed time bounds."""
import argparse,hashlib,json,datetime,itertools
from pathlib import Path
import d12xsr_temporal_domain as T

def run():
    start=datetime.datetime.now(datetime.timezone.utc).isoformat();cases=worlds=0
    intervals=[(a,b)for a in range(5)for b in range(a,5)]
    relations=[None]+[(a,b)for a in range(-5,6)for b in range(a,6)]
    for age,p,q,d,profile in itertools.product(range(4),intervals,intervals,relations,('age','signed')):
        valid=[]
        for pp in range(p[0],p[1]+1):
            for qq in range(q[0],q[1]+1):
                worlds+=1
                if d is not None and not d[0]<=pp-qq<=d[1]:continue
                result=age+pp-qq
                if profile=='age'and result<0:continue
                valid.append((result,pp,qq))
        got=T.analyze(age,p,q,difference=d,profile=profile)
        if not valid:assert got==dict(status='infeasible',answers=None,witnesses=None)
        else:
            vals=sorted({r for r,pp,qq in valid});assert vals==list(range(vals[0],vals[-1]+1))
            assert got['answers']==(vals[0],vals[-1]);assert got['status']==('unique'if len(vals)==1 else'uncertain')
            for value,(pp,qq)in zip(got['answers'],got['witnesses']):assert(value,pp,qq)in valid
        cases+=1
    controls=[
      (T.analyze(10,(3,5),(3,5)),dict(status='uncertain',answers=(8,12))),
      (T.analyze(10,(3,5),(3,5),difference=(0,0)),dict(status='unique',answers=(10,10))),
      (T.analyze(10,(3,5),(3,5),difference=(2,2)),dict(status='unique',answers=(12,12))),
      (T.analyze(10,(3,3),(3,3)),dict(status='unique',answers=(10,10))),
      (T.analyze(10,(3,3),(4,4),difference=(0,0)),dict(status='infeasible',answers=None)),
      (T.analyze(0,(0,1),(1,2)),dict(status='unique',answers=(0,0))),
      (T.analyze(0,(0,1),(1,2),profile='signed'),dict(status='uncertain',answers=(-2,0)))]
    for r,w in controls:assert all(r[k]==v for k,v in w.items())
    invalid=[dict(age=True,p=(1,2),q=(1,2)),dict(age=1,p=[1,2],q=(1,2)),dict(age=1,p=(-1,2),q=(1,2)),dict(age=1,p=(1,2),q=(1,2),difference=(1,False)),dict(age=-1,p=(1,2),q=(1,2)),dict(age=1,p=(1,2),q=(1,2),profile='continuous')]
    for kwargs in invalid:
        try:T.analyze(**kwargs)
        except ValueError:pass
        else:raise AssertionError(kwargs)
    return dict(route='exact_typed_temporal_domain',generation='r2',start_utc=start,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),counts=dict(typed_interval_cases=cases,independent_worlds=worlds,semantic_controls=len(controls),malformed_controls=len(invalid)),source_sha=hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest(),limits=['No raw language interpretation, source corpus text, neural model, held panel or default change.','Reference and query offsets are nonnegative integral elapsed times; age advances linearly with time. These are typed caller assumptions, not a proof of natural-language intent.','Correlated domains with a fixed nonzero offset difference can identify the requested age without equating times. Independent equal-valued baseline literals do not establish such a relation.','Infeasible domain, uncertain feasible interval and unique answer are distinct. Age-profile feasibility can narrow answers; this is explicitly conditional, never an automatic correction to a raw question.'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    with a.out.open('x')as f:json.dump(run(),f,indent=2,sort_keys=True)

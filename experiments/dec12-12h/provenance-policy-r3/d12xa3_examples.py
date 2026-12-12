"""Named deterministic connected witnesses; exact coefficient checks, not additional scores."""
import argparse,hashlib,json
from pathlib import Path
from d12xa3_policy import A
import d12xa3_effects as E
assert hashlib.sha256(Path(E.__file__).read_bytes()).hexdigest()=='de6c8f16b3735fc1b30a22acdebd9a0656aadb326bf2b4a6cd0313cb62957cf0'
# x, rows (a,k,b,out), first graph, second graph, common projection order at
# terminal and whole trace (= minimum difference-support size MINUS one),
# and one signed distinguishing displacement.
CASES=(
 ((1,1,2),((1,2,2,2),(1,0,1,2),(2,0,2,4)), (0,2,1,1,3,4),(1,2,0,0,3,4),1,0,(1,0,1)),
 ((1,2,2),((1,2,1,1),(1,1,1,0),(0,2,2,0)), (0,0,0,3,4,1),(0,0,0,3,4,2),1,1,(1,1,0)),
 ((1,1,1,1,1,1),((1,1,1,0),(1,1,1,0),(0,2,0,0),(0,2,1,0)),
   (0,1,2,3,6,7,8,4),(0,1,2,3,6,7,8,5),2,2,(1,0,1,0,1,0)),
 ((1,1,1),((1,2,1,1),(1,2,1,1),(1,0,1,2),(1,0,1,2),(2,0,2,4),(4,0,2,6)),
   (0,1,0,2,3,2,4,1,5,6,7,5),(0,1,0,2,3,2,4,1,5,6,7,6),1,1,(1,1,0)))
def main():
    rows=[]
    for x,steps,g,h,final,whole,d in CASES:
        opts=A.choices(x,steps)
        n=len(x)
        a=E.terms(x,steps,g);b=E.terms(x,steps,h)
        effects=[]
        for p,q in zip(a,b):
            diff=E.Counter(dict(p));diff.subtract(dict(q))
            f=E.key(diff);effects.append(min((len(set(m))-1 for m,c in f),default=None))
        assert effects[-1]==final and min(t for t in effects if t is not None)==whole
        assert sum(t!=0 for t in d)==final+1
        w=tuple(u+v for u,v in zip(x,d));ans=[]
        for seq in (g,h):
            assert len(seq)==len(opts) and all(j in options for j,options in zip(seq,opts))
            assert set(range(n,n+len(steps)-1))<=set(seq)
            ops=tuple(s[1] for s in steps)
            assert A.execute(x,ops,seq)[0]==steps[-1][-1]
            ans.append(A.execute(w,ops,seq)[0])
        assert ans[0]!=ans[1]
        rows.append(dict(physical=x,observed=steps,assignments=[g,h],same_on_up_to=effects,delta=d,terminal_values=ans))
    return dict(route='symbolic witness verification, not sample expansion',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),unchanged_polynomial=None,examples=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    a.out.write_text(json.dumps(main(),sort_keys=True,separators=(',',':')))

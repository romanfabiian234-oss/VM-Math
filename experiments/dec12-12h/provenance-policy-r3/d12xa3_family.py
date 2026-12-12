"""Exhaustive observable transcript denominator; no model or language corpus."""
from pathlib import Path
import argparse, collections, hashlib, itertools, json
import d12xa3_policy as P
assert P.H(Path(P.__file__))=='d9b45c0eb5f80f3987dc0f664f1e7fdbb882da6e010834494ed856e3e79211e5'
A=P.A
def next_steps(refs):
    # Presence only. Even a single available occurrence may be used twice.
    v=sorted(set(refs))
    for a,k,b in itertools.product(v,range(3),v):
        y=A.op(a,k,b)
        if 0<=y<=6:yield a,k,b,y

def transcripts():
    # All connected traces of 2 or 3 binary instructions, no division.
    for x in itertools.combinations_with_replacement(range(1,4),3):
        for r in next_steps(x):
            y=r[-1]
            for s in next_steps(x+(y,)):
                z=s[-1]
                used=y in s[::2]
                if used:yield x,(r,s)
                for t in next_steps(x+(y,z)):
                    tail=t[::2]
                    if (used and z in tail) or (not used and sorted([y,z])==sorted(tail)):
                        yield x,(r,s,t)

def admitted(x,steps):
    a=A.Attachments(x,steps)
    assert a.count>0
    if a.count==1:return 'one_graph',None
    if a.count>48:return 'over_graph_cap',None
    t=P.Task(x,steps)
    if len(list(t.split(t.all,t.Q)))>10:return 'over_test_cap',None
    return 'in',t

def line(x,steps):
    return json.dumps((x,steps),separators=(',',':')).encode('ascii')+b'\n'

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    start=P.now(); stats=collections.defaultdict(collections.Counter); by_k=collections.Counter(); totals=collections.Counter(); h=hashlib.sha256()
    for x,r in transcripts():
        stat=stats[len(r)]
        kind,t=admitted(x,r);stat['seen']+=1;stat[kind]+=1
        if t is None:continue
        h.update(line(x,r))
        k=len(list(t.split(t.all,t.Q)))
        by_k[k]+=1;stat['one_function' if t.size==1 else 'ambiguous']+=1
        totals['graphs']+=len(t.X);totals['terminal_groups']+=t.size
        for scope in ('physical','register'):
            pool=t.pool(scope); cells={}
            for g,f in zip(t.X,t.label):
                ans=tuple(g[slot]==j for slot,j in pool)
                if cells.setdefault(ans,f)!=f:
                    stat[scope+'_alone_inadequate']+=1
                    break
        stat['observed_zero']+=int(any(not row[-1] for row in r))
    summary=dict(route='finite family frozen before policy scoring; connected and nonnegative observations only',source_sha=P.H(Path(__file__)),started=start,finished=P.now(),sha=h.hexdigest(),counts=stats,tests=by_k,totals=totals)
    a.out.write_text(json.dumps(summary,sort_keys=True,indent=1))
if __name__=='__main__':main()

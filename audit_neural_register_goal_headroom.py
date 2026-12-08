"""Offline planning baseline for possible learned goal-conditioned register editing."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

CAP=127
POLICY=(3,8)


def one_step(state,action):
    op,dst,x,y=action
    z=state[x]+state[y] if op=="+" else state[x]-state[y]
    if z==state[dst] or not -CAP<=z<=CAP:
        return None
    w=list(state);w[dst]=z
    return tuple(w)


def goal_ok(state,goal):
    return all(state[i]==v for i,v in goal)


def replay(state,menu,path,goal):
    for idx in path:
        state=one_step(state,menu[idx])
        if state is None:
            return False
    return goal_ok(state,goal)


def cases(seed):
    rng=Random(seed)
    for i in range(24):
        depth=5+i%3
        for attempt in range(120):
            start=tuple(rng.randrange(-18,19) for _ in range(6))
            menu=tuple(sorted(set((rng.choice(("+","-")),rng.randrange(3,6),rng.randrange(6),rng.randrange(6)) for j in range(40))))
            menu=tuple(rng.sample(menu,8))
            def target():
                st=start;p=[];seen={st};dependencies=[]
                for _ in range(depth):
                    branches=[(j,x) for j,a in enumerate(menu) if (x:=one_step(st,a)) is not None and x not in seen]
                    if not branches:return None
                    j,st=rng.choice(branches);p.append(j);seen.add(st);dependencies.append(menu[j][1])
                if len(set(dependencies))<2 or all(st[j]==start[j] for j in (3,4,5)):return None
                goals=tuple((j,st[j]) for j in (4,5))
                return goals,p
            a,b=target(),target()
            if a is None or b is None or a[0]==b[0] or goal_ok(start,a[0]) or goal_ok(start,b[0]):continue
            if not replay(start,menu,a[1],a[0]) or not replay(start,menu,b[1],b[0]):raise ValueError("invalid offline witness")
            yield i,start,menu,depth,(a,b)
            break
        else:raise ValueError("failed to generate verified bounded goal twins")


def solve(start,menu,goal,limit,beam_size):
    # Offline comparator only; never fed to a learned live policy.
    live=[(start,())];seen={start};n=0
    for t in range(limit):
        y=[]
        for st,path in live:
            for i,a in enumerate(menu):
                n+=1
                z=one_step(st,a)
                if z is None or z in seen:continue
                seen.add(z);new=(*path,i)
                if goal_ok(z,goal):return new,n
                rank=sum(abs(z[j]-v) for j,v in goal)
                y.append((rank,i,z,new))
        y.sort(key=lambda x:(x[0],x[1],x[3]))
        live=[(z,p) for _,_,z,p in y[:beam_size]]
    return None,n


def run(a):
    c=process_time();t=perf_counter()
    rows=list(cases(a.seed));m=defaultdict(Counter); details=[]
    for i,start,menu,depth,pair in rows:
        st={}
        for w in POLICY:
            out=[]
            for goal,_ in pair:
                path,n=solve(start,menu,goal,depth,w)
                if path is not None and not replay(start,menu,path,goal):raise ValueError("beam returned false certificate")
                out.append(path is not None)
                m[str(w)].update(rows=1,solved=path is not None,checks=n)
            m[str(w)]["pairs"]+=all(out)
            st[str(w)]=out
        details.append(dict(id=i,depth=depth,outcomes=st))
    payload=dict(seed=a.seed,cases=48,pairs=len(rows),results=m,details=details,
            fixture_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
            note="Offline cases have witnessed goal reachability, not guaranteed shortest path. Beam failure is not a no-solution result.",
            cpu_seconds=process_time()-c,wall_seconds=perf_counter()-t)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp");p.write_text(json.dumps(payload,indent=2)+"\n");p.replace(a.out)
    print(json.dumps(m))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())

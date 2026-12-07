"""Choose measurements that resolve the target, not all latent trajectory details."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
import math
from mass_gap import bounded


@dataclass(frozen=True,order=True)
class Measure:
    location:int
    interval:int=1
    cost:int=1


def histories(start,gaps,anchors=(),*,limit=16384):
    """Preserve each distinct mass path (zero gaps cannot duplicate prior mass)."""
    if len(gaps)>16 or not 1<=limit<=16384:
        raise ValueError("path limit")
    stages=defaultdict(set)
    for p,v in anchors:
        if not 0<=p<=len(gaps):
            raise ValueError("anchor out of range")
        stages[p].add(bounded(v))
    start=bounded(start)
    if stages[0] and stages[0]!={start}:
        return ()
    states=[(start,)]
    for k,d in enumerate(gaps,1):
        d=bounded(d)
        nxt=[]
        for path in states:
            for v in sorted({path[-1]+d,path[-1]-d}):
                if v>=0 and (not stages[k] or stages[k]=={v}):
                    nxt.append((*path,v))
                    if len(nxt)>limit:
                        return None
        states=nxt
    return tuple(states)


def observation(path,m):
    return path[m.location] if m.interval==0 else path[m.location]//m.interval


def partition(paths,measure):
    sets=defaultdict(list)
    for p in paths:
        sets[observation(p,measure)].append(p)
    return tuple(tuple(s) for s in sets.values())


def stats(parts,target):
    total=sum(map(len,parts))
    sizes=[len({p[target] for p in part}) for part in parts]
    return max(sizes), Q(sum(len(p)*s for p,s in zip(parts,sizes)),total)


def one_question(paths,target,options,method):
    """One measurement: min worst, min prior-average, or max outcome entropy."""
    if not paths or not options:
        raise ValueError("need consistent paths and measurement options")
    if method=="near":
        return min(options,key=lambda m:(abs(m.location-target),m.cost,m.location,m.interval))
    def key(m):
        parts=partition(paths,m)
        worst,avg=stats(parts,target)
        if method=="worst":
            return worst,avg,m.cost,m
        if method=="mean":
            return avg,worst,m.cost,m
        if method=="entropy":
            # Max entropy of outcomes is not max certainty about the target.
            ent=-sum((len(p)/len(paths))*math.log2(len(p)/len(paths)) for p in parts)
            return -ent,m.cost,m
        raise ValueError("unknown policy")
    return min(options,key=key)


def adaptive(paths,target,options,budget,*,greedy=False):
    """Evaluate exact finite minimax decision tree; optimize only scope under cap."""
    if not paths or len(paths)>512 or len(options)>12 or not 0<=budget<=3:
        raise ValueError("decision tree cap")
    if any(not 0<=m.location<len(paths[0]) or m.cost<1 or m.interval<0 for m in options):
        raise ValueError("invalid measure")
    options=tuple(options)
    vals=tuple(p[target] for p in paths)
    observed=tuple(tuple(observation(p,m) for p in paths) for m in options)

    def parts(rows,mi):
        out=defaultdict(list)
        for r in rows:
            out[observed[mi][r]].append(r)
        return tuple(tuple(x) for x in out.values())

    @lru_cache(maxsize=20000)
    def run(rows,remain,allow):
        k=len({vals[r] for r in rows})
        best=(k,Q(k),None)
        if k<=1 or not remain:
            return best
        candidates=[]
        for i in allow:
            if options[i].cost>remain:
                continue
            children=parts(rows,i)
            if len(children)<2:
                continue
            worst,avg=stats(tuple(tuple(paths[r] for r in ch) for ch in children),target)
            candidates.append((worst,avg,i,children))
        if greedy:
            candidates=sorted(candidates)[:1]
        for _,_,i,kids in candidates:
            u=tuple(j for j in allow if i!=j)
            branch=[run(z,remain-options[i].cost,u) for z in kids]
            criterion=(max(a for a,b,c in branch),
                       sum(len(z)*b for z,(a,b,c) in zip(kids,branch))/len(rows))
            if criterion<best[:2]:
                best=(*criterion,i)
        return best

    worst,mean,index=run(tuple(range(len(paths))),budget,tuple(range(len(options))))
    return worst,mean,options[index] if index is not None else None,run.cache_info().misses


def noise_partitions(paths,m,radius):
    """A bounded measurement error creates overlapping possibility buckets."""
    if m.interval<1 or type(radius) is not int or not 0<=radius<=16:
        raise ValueError("noise model needs a bounded integral interval and radius")
    possibilities=defaultdict(list)
    for p in paths:
        o=observation(p,m)
        for report in range(max(0,o-radius),o+radius+1):
            possibilities[report].append(p)
    return {v:tuple(rows) for v,rows in possibilities.items()}


def noise_worst(paths,m,target,radius):
    return max(len({p[target] for p in rows})
               for rows in noise_partitions(paths,m,radius).values())


def count_joint(start,gaps,anchors,target,measure,*,max_states=32768):
    """Count distinct complete histories by target value and observation; no path list."""
    if not 0<=target<=len(gaps) or not 0<=measure.location<=len(gaps):
        raise ValueError("query index")
    if not 1<=max_states<=65536 or len(gaps)>60 or measure.interval<0:
        raise ValueError("joint state cap")
    start=bounded(start)
    gaps=tuple(map(bounded,gaps))
    guards=defaultdict(set)
    for i,v in anchors:
        if not 0<=i<=len(gaps):
            raise ValueError("anchor index")
        guards[i].add(bounded(v))
    if guards[0] and guards[0]!={start}:
        return {},0
    def observed(x):
        return x if measure.interval==0 else x//measure.interval
    start_key=(start,start if target==0 else None,
               observed(start) if measure.location==0 else None)
    state={start_key:1}
    visits=0
    for i,d in enumerate(gaps,1):
        nxt=defaultdict(int)
        for (now,goal,obs),count in state.items():
            for v in {now+d,now-d}:
                visits+=1
                if v>=0 and (not guards[i] or guards[i]=={v}):
                    k=(v,v if i==target else goal,observed(v) if i==measure.location else obs)
                    nxt[k]+=count
                    if len(nxt)>max_states:
                        return None,visits
        state=nxt
        if not state:
            break
    results=defaultdict(int)
    for (_,goal,obs),num in state.items():
        results[goal,obs]+=num
    return dict(results),visits


def joint_stats(counts):
    holders=defaultdict(set)
    mass=defaultdict(int)
    for (goal,obs),n in counts.items():
        holders[obs].add(goal)
        mass[obs]+=n
    sizes={obs:len(s) for obs,s in holders.items()}
    return max(sizes.values()),Q(sum(mass[o]*s for o,s in sizes.items()),sum(mass.values()))

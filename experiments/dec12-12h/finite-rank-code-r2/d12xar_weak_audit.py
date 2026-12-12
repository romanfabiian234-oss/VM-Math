"""How often does one numeric answer isolate a signed function?
TRAIN-only screen, not a claim of natural-language correctness.
"""
from pathlib import Path
from itertools import permutations
from collections import Counter,defaultdict
from hashlib import sha256
import random,json,re,argparse
import d12xar_chart_check_v2 as V
R=V.R;S=R.S;E=S.E

def screen(src):
    W=V.modules();B=W.B;T,A,L=W.U.read(src)
    known={r[0]:r for r in T}
    extra={r[0]for r in A}
    seen=set();records=[]
    reps,_=S.build()
    for item in B.raw(src,'train'):
        try:t,x=B.parse_extended(item['question'])
        except ValueError:continue
        if len(x)!=3 or len(set(x))!=3 or min(x)<1:continue
        if t in seen or int(sha256(' '.join(t).encode()).hexdigest(),16)%7==0:continue
        y=re.search(r'####\s*([0-9]+)\s*$',item['answer'])
        if not y:continue
        y=int(y[1]);seen.add(t)
        values=defaultdict(list)
        for p in reps:
            v=S.D.Q.value(p,x)
            if v is not None:values[v].append(p)
        status,data=B.qualify(item)
        shown=re.findall(r'<<([^<>]+)>>',item['answer'])
        count=min(3,len(shown))
        old=t in known
        if old:
            assert data is not None and data[4]is None and y==known[t][3]
            assert any(E.key(q)==E.key(known[t][1])for q in values.get(y,[]))
        family='prior'if old else 'auxiliary'if t in extra else ['none','one','two','longer'][count]
        records.append(dict(t=t,x=x,y=y,values=dict(values),status=status,family=family))
    return records

def bucket(n):
    return 'zero'if not n else 'one'if n==1 else 'two'if n==2 else 'many'
def summary(src):
    rows=screen(src);summ=defaultdict(Counter);by=defaultdict(Counter)
    rng=random.Random(381)
    bins=defaultdict(list);eligible=[]
    for i,r in enumerate(rows):
        y=r['y'];family=r['family'];answers=r['values'].get(y,[])
        summ[family][bucket(len(answers))]+=1
        by[r['status']][bucket(len(answers))]+=1
        bins[family,len(str(y))].append(i)
        if len(answers)==1 and family not in ('prior','auxiliary'):
            eligible.append((r['t'],r['x'],answers[0],r['y'],family))
    shuffle=defaultdict(Counter)
    # Every comparison changes the final integer but preserves digit length
    # and source family. Sampling with replacement within each example.
    for (family,d),indices in sorted(bins.items()):
        candidates=[rows[i]['y']for i in indices]
        for i in indices:
            r=rows[i];pool=[v for v in candidates if v!=r['y']]
            if not pool:continue
            s=shuffle[family]
            s['sampled']+=1;s['true_unique']+=int(len(r['values'].get(r['y'],[]))==1)
            for _ in range(100):
                s['draws']+=1
                s['shuffled_unique']+=int(len(r['values'].get(rng.choice(pool),[]))==1)
    return dict(route='answer_identifiability',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        n=len(rows),families=summ,by_status=by,eligible=len(eligible),digest=R.digest(eligible),control=shuffle,
        note='Three distinct strictly positive input literals, exact signed partial-function classes, TRAIN only. Uniqueness does not prove grounding or that all slots should be used. No fit or challenge access.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True)
    p.add_argument('--train',type=Path,required=True)
    a=p.parse_args()
    result=summary(a.train)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True)
if __name__=='__main__':main()

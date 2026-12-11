"""Audit typed operations in pinned SCHEDBench against independent classic JSPLIB rows."""
import argparse,json,re,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from zipfile import ZipFile
from experiment_queue import atomic

SHA='c413f3c1c514decd46acbfd4b6706451c7cc58a39903264601ae64ceb50cfce2'
ZIP='1b7e5963022987097140f74f620e450f0303d4d9c1785003c48a99c9a5f05f78'
STEPS=re.compile(r'\bStep\s+(\d+)\b',re.I)
PAT=re.compile(r'\bStep\s+(\d+)\s+(?:uses|is\s+at|runs\s+on|runs\s+at|at|on|requires|is\s+on|is\s+processed\s+at)\s+(?:the\s+)?([\w][\w .&/()\-]*?)\s+for\s+(\d+)\s+(seconds?|minutes?|hours?|days?|weeks?|time\s+units?|units?)\b',re.I)
def content(p,h):
    b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h;return b
def parse(t):
    want=[int(i) for i in STEPS.findall(t)]
    raw=PAT.findall(t)
    if not raw or [int(r[0]) for r in raw]!=want:return None,'unrecognized_or_partial_grammar'
    out=[];unit=set()
    for ix,m,p,u in raw:
        n=int(ix); val=int(p);unit.add(' '.join(u.lower().rstrip('s').split()))
        if val<=0:return None,'nonpositive_duration'
        if n==1:out.append([])
        if not out or n!=len(out[-1])+1:return None,'noncontiguous_step_scope'
        out[-1].append((' '.join(m.lower().split()),val))
    if len(unit)!=1:return None,'mixed_unit'
    return out,None
def instance(s):
    lines=[x.strip() for x in s.decode().splitlines() if x.strip() and not x.lstrip().startswith('#')]
    j,m=map(int,lines[0].split());out=[]
    for q in lines[1:]:
        a=list(map(int,q.split()));assert len(a)==2*m
        out.append(list(zip(a[::2],a[1::2])))
    assert len(out)==j;return out
def maps(a,b):
    if list(map(len,a))!=list(map(len,b)):return 'shape',None
    f={};g={}
    for x,y in zip(a,b):
        for (key,p),(nm,d) in zip(x,y):
            if p!=d:return 'duration_or_order_differs',None
            if (key in f and f[key]!=nm) or (nm in g and g[nm]!=key):return 'machine_binding_not_bijective',None
            f[key]=nm;g[nm]=key
    return 'aligned',[[[f[key],p] for key,p in seq] for seq in a]
def numeric_lower(a):
    d=Counter()
    for j in a:
        for k,t in j:d[k]+=t
    return max(max(d.values()),max(sum(t for _,t in j) for j in a))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True)
    p.add_argument('--zip',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rows=[json.loads(l) for l in content(a.bench,SHA).splitlines()]
    content(a.zip,ZIP)
    with ZipFile(a.zip) as ff:
        names=ff.namelist();choose=next(n for n in names if n.endswith('/instances.json'))
        meta={x['name']:x for x in json.loads(ff.read(choose))}
        inst={k:instance(ff.read(choose.rsplit('/',1)[0]+'/'+v['path'])) for k,v in meta.items()}
    fam=Counter(r['source_family'] for r in rows)
    assert len({(r['source_family'],r['source_instance']) for r in rows})==len(rows)
    sc=Counter();support=Counter(); aligned={}; cases=[];bks_less_lb=0;bks_diff=0
    for r in rows:
        if r['source_family']!='JSPLib':continue
        key=r['source_instance'];k=key.removesuffix('js');z=inst.get(k);group=re.sub(r'\d+','',key)
        if z:support[group]+=1
        out,reason=parse(r['problem_text'])
        if reason:sc[reason]+=1;continue
        sc['parsed_all_steps']+=1
        if z is None:sc['no_independent_canonical_copy']+=1;continue
        mode,ir=maps(out,z);sc[mode]+=1
        if ir is None:continue
        lb=numeric_lower(ir);flag=r['bks']<lb
        bks_less_lb+=flag
        opt=meta[k]['optimum'];diff=opt is not None and opt!=r['bks']
        bks_diff+=diff
        aligned[key]=dict(jobs=len(ir),row_ops=len(ir[0]),bks=r['bks'],simple_lower=lb,
                           canonical_optimum=opt,formal_sha=hashlib.sha256(json.dumps(ir).encode()).hexdigest())
        if flag or diff:cases.append(dict(name=key,below_lower_bound=flag,known_optimum_difference=diff,published_bks=r['bks'],meta_opt=opt,lower=lb))
    atomic(a.out,dict(route='schedbench_independently_anchored_operations',source_rows=len(rows),families=dict(fam),canonical_available=support,
      parse_and_alignment_counts=sc,aligned=aligned,lower_bound_contradictions=bks_less_lb,optimal_metadata_disagreements=bks_diff,flagged=cases,
      note='Generated surface forms over canonical source instances, not independent human text. Alignment requires exact duration/order plus one global machine bijection. Classic source metadata can be stale; simple lower bound violations require separate reconciliation. No benchmark text or raw operation matrix published.'))
if __name__=='__main__':main()

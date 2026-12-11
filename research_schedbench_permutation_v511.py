"""Reconcile anonymized job ordering with independently pinned canonical operations."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from zipfile import ZipFile
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,ZIP,parse,content,instance,numeric_lower

def bind(can,desc):
    o=lambda a:tuple(v for _,v in a)
    wanted=defaultdict(list)
    for i,j in enumerate(can):wanted[o(j)].append(i)
    if Counter(map(o,can))!=Counter(map(o,desc)):return None,'duration_row_multiset_differs',False
    order=sorted(range(len(desc)),key=lambda i:len(wanted[o(desc[i])]))
    dup=any(len(x)>1 for x in wanted.values())
    def extend(i,f,r,seen,matched):
        if i==len(order):return f,matched
        row=order[i]; seq=desc[row]
        for j in wanted[o(seq)]:
            if j in seen:continue
            h=f.copy();m=r.copy()
            for (n,_),(k,_) in zip(seq,can[j]):
                if (k in h and h[k]!=n) or (n in m and m[n]!=k):break
                h[k]=n;m[n]=k
            else:
                a=extend(i+1,h,m,seen|{j},matched+[(row,j)])
                if a:return a
        return None
    val=extend(0,{},{},set(),[])
    if not val:return None,'machine_binding_not_bijective',dup
    f,line=val
    assert len(f)==len(set(f.values())) and len(line)==len(can)==len(desc)
    for drow, crow in line:assert desc[drow]==[(f[k],t) for k,t in can[crow]]
    return (f,sorted(line)),None,dup

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True)
    p.add_argument('--zip',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rows=[json.loads(l) for l in content(a.bench,SHA).splitlines()]
    content(a.zip,ZIP)
    cnt=Counter();details={};flags=[];known=set()
    with ZipFile(a.zip) as ff:
        prefix=next(n for n in ff.namelist() if n.endswith('/instances.json'))
        meta={x['name']:x for x in json.loads(ff.read(prefix))}
        for r in rows:
            if r['source_family']!='JSPLib':continue
            name=r['source_instance'];k=name.removesuffix('js')
            if k not in meta:cnt['no_canonical_copy']+=1;continue
            j=meta[k];can=instance(ff.read(prefix.rsplit('/',1)[0]+'/'+j['path']))
            out,err=parse(r['problem_text'])
            if err:cnt[err]+=1;continue
            try_b,err,dup=bind(can,out)
            if err:cnt[err]+=1;continue
            f,line=try_b;cnt['bind_ok']+=1;cnt['jobs_permuted']+=any(i!=j for i,j in line);cnt['duplicate_row_pattern']+=dup
            low=numeric_lower(can);known.add(k)
            opt=j['optimum'];bks=r['bks']
            if bks<low or opt is not None and bks!=opt:
                flags.append(dict(source=name,schedbench_bks=bks,canonical_optimum=opt,simple_lower=low,violates_simple_lower=bks<low))
            details[name]=dict(job_count=len(can),steps=len(can[0]),machine_count=len(f),canonical_root=k,
                bks=bks,canonical_optimum=opt,simple_lower=low,job_order_permuted=any(i!=j for i,j in line),
                mapping_sha=hashlib.sha256(json.dumps(line).encode()).hexdigest())
    atomic(a.out,dict(route='strict_job_permutation_and_bijective_machine_binding',count=cnt,roots=len(known),flags=flags,aligned=details,
      notes='Find a one-to-one row bijection by ordered duration tuples, plus a global machine-label bijection verified operation by operation. Metadata differences are not proof of objective errors unless checked independently. This checks numeric equivalence only, not human text diversity.'))
if __name__=='__main__':main()

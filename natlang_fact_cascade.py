"""Oracle-rules diagnostic: how text atom errors propagate into final proof outcomes."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np

from natlang_atoms import DIAGNOSTIC,candidates
from natlang_fact_model import vector
from proofwriter_formal import closure_ref,parse_fact,parse_rule
from proofwriter_owa import Atom,decide
from proofwriter_probe import SELECTED,label


def proposed(text,bank,modes):
    co=candidates(text)
    if not co:
        return {key:set() for key in modes}
    result={}
    for key,(variant,cut,unanimity) in modes.items():
        x=np.array([vector(text,p,variant) for p in co])
        p=[]
        for w in bank[variant]:
            z=x@w
            n=np.exp(z-z.max(axis=1,keepdims=True))
            p.append(n/n.sum(axis=1,keepdims=True))
        p=np.array(p)
        idx=np.argmax(p.mean(axis=0),axis=1)
        out=set()
        for j,v in enumerate(idx):
            if not v or p[:,j,v].mean()<cut:
                continue
            if unanimity and not all(np.argmax(z[j])==v and z[j,v]>=cut for z in p):
                continue
            a,b=co[j]
            out.add(Atom(b,(a,),v==1))
        result[key]=out
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    t,cpu=perf_counter(),process_time()
    modes={'linked_forced':('link',0.,False),'linked_consensus':('link',.8,True),
           'local_strict_consensus':('local',.95,True)}
    with np.load(a.weights,allow_pickle=False) as f:
        bank={k:[f[f'{k}_{seed}'] for seed in (7,23,47)] for k in ('link','local')}
    all_stats={k:Counter() for k in (*modes,'oracle_filtered_linked','reference_full')}
    digest=sha256()
    with a.source.open('rb') as stream:
        for raw in stream:
            digest.update(raw)
            d=json.loads(raw)
            if d['id'] in DIAGNOSTIC:
                continue
            gold={parse_fact(x['representation']) for x in d['triples'].values()}
            rules=tuple(parse_rule(x['representation']) for x in d['rules'].values())
            qs=[(parse_fact(x['representation']),label(x['answer'])) for x in d['questions'].values()]
            predicted=defaultdict(set)
            for s in d['sentences'].values():
                if isinstance(s,str):
                    for k,x in proposed(s,bank,modes).items():
                        predicted[k].update(x)
            predicted['oracle_filtered_linked']=predicted['linked_forced']&gold
            predicted['reference_full']=gold
            for key,found in predicted.items():
                stats=all_stats[key]
                stats['theories']+=1
                stats['spurious_atoms']+=len(found-gold)
                stats['valid_atoms']+=len(found&gold)
                stats['missed_atoms']+=len(gold-found)
                proof=closure_ref(tuple(found),rules,tuple(x for x,z in qs))
                for question,ref in qs:
                    ans=decide(proof,question)
                    stats['questions']+=1
                    stats[ans]+=1
                    if ans in ('proved','refuted'):
                        stats['substantive_correct']+=ans==ref
                        stats['substantive_wrong']+=ans!=ref
                    if ans=='unknown':
                        stats['unknown_correct']+=ref=='unknown'
                        stats['known_unresolved']+=ref!='unknown'
    if digest.hexdigest()!=SELECTED['natlang']:
        raise ValueError('official bytes changed')
    a.out.write_text(json.dumps(dict(results=all_stats,sha256=SELECTED['natlang'],
                          excluded=sorted(DIAGNOSTIC),cpu_s=process_time()-cpu,
                          wall_s=perf_counter()-t,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                          sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()

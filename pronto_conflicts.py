"""Diagnose contradiction without using it to prove arbitrary conclusions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
import zipfile

from pronto_certificate import build,check
from pronto_horn_probe import SHA,SOURCE,REF
from pronto_oxford import parse_ground
from pronto_sat import problem,prove,satisfiable


def minimal_clause_core(cnf):
    """Deletion-minimal, not necessarily smallest cardinality."""
    core=list(cnf)
    if satisfiable(core)[0]:
        raise ValueError('inconsistent clause set required')
    for j in range(len(cnf)-1,-1,-1):
        candidate=core[:j]+core[j+1:]
        if not satisfiable(candidate)[0]:
            core=candidate
    return tuple(core)


def one_sentence_repairs(context,question):
    clauses=context[:-1].split('. ')
    results=Counter()
    for i,s in enumerate(clauses):
        reduced=clauses[:i]+clauses[i+1:]
        if not reduced:
            continue
        result=prove('. '.join(reduced)+'.',question,ground_parser=parse_ground).status
        results[result]+=1
    return dict(results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if sha256(a.archive.read_bytes()).hexdigest()!=SHA:
        raise ValueError('wrong archive')
    t,cpu=perf_counter(),process_time()
    all_counts=Counter()
    ids={}
    with zipfile.ZipFile(a.archive) as z:
        for file in z.infolist():
            if not file.filename.endswith('.json') or '/' in file.filename:
                continue
            if file.file_size>2_000_000:
                raise ValueError('benchmark panel exceeds cap')
            d=json.loads(z.read(file.filename))
            local={}
            for k,row in d.items():
                x=row['test_example']
                body,q=x['question'],x['query']
                base,_,_,n=problem(body,q,ground_parser=parse_ground)
                if satisfiable(base)[0]:
                    continue
                c=minimal_clause_core(base)
                cert=build(c,n)
                minimal=all(satisfiable(c[:i]+c[i+1:])[0] for i in range(len(c)))
                repairs=one_sentence_repairs(body,q)
                valid={t for t,n in repairs.items() if t in ('proved','refuted','undetermined') and n}
                local[k]=dict(size=len(c),core_verified=check(c,n,cert) and not cert.satisfied,
                              deletion_minimal=minimal,one_sentence_outcomes=repairs)
                all_counts['contradictions']+=1
                all_counts['core_verified']+=local[k]['core_verified']
                all_counts['deletion_minimal']+=minimal
                all_counts['any_consistent_single_removal']+=bool(valid)
                all_counts['outcome_varies_across_repairs']+=len(valid)>1
                all_counts['both_proved_and_refuted_repaired']+={'proved','refuted'}<=valid
            if local:
                ids[file.filename]=local
    a.out.write_text(json.dumps(dict(source=SOURCE,revision=REF,archive_sha256=SHA,
                          aggregate=dict(all_counts),panels=ids,cpu_s=process_time()-cpu,
                          wall_s=perf_counter()-t,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                          sort_keys=True,indent=2)+'\n')
    assert all_counts['contradictions']==all_counts['deletion_minimal']==all_counts['core_verified']


if __name__=='__main__':
    main()

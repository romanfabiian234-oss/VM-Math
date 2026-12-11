"""Objective checks only on material roots newly admitted by milestone reconciliation."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile
from random import Random
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_milestone_v520 import PSP,STRUCTS,canonical,grammar,render,align
from research_rcpsp_dropped_edges_v518 import verified
from research_rcpsp_objective_witness_v519 import OPT,walk

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True)
    p.add_argument('--zip',type=Path,required=True);p.add_argument('--structs',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--opt',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    G=grammar(json.loads(content(a.structs,STRUCTS)));content(a.zip,PSP)
    cs=json.loads(a.audit.read_text())['caseload'];old=json.loads(a.old.read_text())['caseload']
    take=[k for k,v in cs.items() if v['material'] and k not in old];assert len(take)==9
    data={r['source_instance']:r for r in map(json.loads,content(a.bench,SHA).splitlines()) if r['source_family']=='RCPSP-SM'}
    O={}
    for l in content(a.opt,OPT).decode().splitlines():
        if re.fullmatch(r'\s*\d+\s+\d+\s+\d+\s+\d+\.\d+\s*',l):
            p0,q,v,t=l.split();O[f'j30{int(p0)}_{int(q)}.sm']=int(v)
    assert len(O)==480
    cases={};proof={}
    with ZipFile(a.zip) as z:
        ns={k.rsplit('/',1)[-1]:k for k in z.namelist()}
        for q,k in enumerate(take):
            C,V,E=canonical(z.read(ns[k]));source=data[k]
            v,w=render(source['problem_text'],G);assert v and not w
            g,w=align((C,V,E),v);assert g and not w
            ok,foreign,missing,order,mp,got=g;assert not foreign and missing==cs[k]['missing']
            s,f=min(V),max(V);extra={(s,i) for i in V if i!=s}|{(i,f) for i in V if i!=f}
            prose=got|extra;canonical0=E|extra
            a0,tc,lb=walk(C,V,prose,Random(52201+q),240);b0,bt,clb=walk(C,V,canonical0,Random(52201+q),240)
            assert b0>=O[k]>=clb and verified(C,V,prose,tc)
            if a0<O[k]:
                assert not verified(C,V,canonical0,tc);proof[k]=tc
            cases[k]=dict(upper=a0,original_opt=O[k],original_check_upper=b0,published_bks=source['bks'])
    cert=a.out.with_suffix('.witnesses.json');atomic(cert,proof)
    atomic(a.out,dict(route='newly_reconciled_rcpsp_objective_comparison',checked=len(take),proved_objective_difference=len(proof),cases=cases,
      notes='Search only newly decoded material roots. Best found schedule is an upper bound. Validated schedules below published original optimum give strict objective differences.'))
if __name__=='__main__':main()

"""Create source-group-separated audit pointers, not a training dataset."""
import argparse,json,re,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA

def key(size,source):
    m=re.fullmatch(r'j'+str(size)+r'(\d+)_(\d+)\.sm',source)
    if not m:raise ValueError('unknown native instance root')
    return f'j{size}:parameter_{int(m[1])}'
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--state',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    audit=[]
    for n in (30,60,90,120):
        d=json.loads((a.state/f'v524-size{n}.json').read_text());assert d['rows']==len(d['cases'])==100
        w=json.loads((a.state/f'v525-size{n}.json').read_text());proof=set(w['proved'])
        for source,q in sorted(d['cases'].items()):
            audit.append(dict(source_instance=source,size=n,parameter_group=key(n,source),
             missing_edges=q['edges_missing'],material_missing_edges=q['material'],objective_difference_by_independent_bounds=source in proof))
    assert len({r['source_instance'] for r in audit})==400
    out=[];counts={}
    for n in (30,60,90,120):
        rows=[q for q in audit if q['size']==n]
        groups=sorted({q['parameter_group'] for q in rows if not q['missing_edges']},key=lambda z:hashlib.sha256(('vm-math scope holdout 526 '+z).encode()).digest())
        keep=set(groups[:max(1,len(groups)//4)]) if len(groups)>1 else set(groups)
        C=Counter()
        for r in rows:
            status='quarantined_changed_graph' if r['missing_edges'] else ('confirmation_only' if r['parameter_group'] in keep else 'admission_diagnostics_only')
            out.append(r|{'disposition':status})
            C[status]+=1
        counts[str(n)]=dict(C)
    A={r['parameter_group'] for r in out if r['disposition']=='confirmation_only'}
    B={r['parameter_group'] for r in out if r['disposition']=='admission_diagnostics_only'}
    assert not A&B
    C=Counter(r['disposition'] for r in out);assert C['quarantined_changed_graph']==307
    through=sum(r['objective_difference_by_independent_bounds'] for r in out);assert through==29
    atomic(a.out,dict(route='rcpsp_source_group_manifest',dataset='SCHEDBench pinned release',dataset_sha256=SHA,counts=C,by_size=counts,
        independently_proved_objective_differences=through,rcpsp_single_mode_instances=out,
        notes='IDs and audit tags only. All records excluded from training here. Confirmation groups split by canonical parameter group, not text variants. No objective key published in this artifact. Quarantined text is not amended by guessing missing edges.'))
if __name__=='__main__':main()

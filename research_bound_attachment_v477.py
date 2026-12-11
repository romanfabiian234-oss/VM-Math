"""Controlled scope/attachment test; not evidence of transfer to natural text."""
import argparse,gzip,io,json
from pathlib import Path
from random import Random
from collections import Counter,defaultdict
from audit_nl4opt_bound_scope_v246 import build,lex
from experiment_queue import atomic
from research_frozen_bound_transfer_v476 import N,torch,batchpred,find_anchor,scores,tokenize

FAMILIES={
 'separate_clauses': [
    ('For {x}, set a minimum of {l} units. For {y}, the limit is no more than {u} units.',[(0,1),(1,0)]),
    ('For {y}, the limit is no more than {u} units. For {x}, set a minimum of {l} units.',[(0,1),(1,0)])],
 'fronted_subject': [
    ('At least {l} units of {x} are required; {y} can use at most {u} units.',[(0,1),(1,0)]),
    ('{y} can use at most {u} units; at least {l} units of {x} are required.',[(0,1),(1,0)])],
 'shared_cue': [
    ('Order at least {l} units of {x} and {u} units of {y}.',[(0,1),(1,1)]),
    ('Order at most {l} units of {x} and {u} units of {y}.',[(0,0),(1,0)])],
 'negated_cue': [
    ('Do not allow {x} below {l} units. Do not allow {y} above {u} units.',[(0,1),(1,0)]),
    ('Do not allow {x} above {l} units. Do not allow {y} below {u} units.',[(0,0),(1,1)])],
 'distractor_parenthetical': [
    ('Order at least (do not exceed store space) {l} units of {x}. Order {y} up to {u} units.',[(0,1),(1,0)]),
    ('Order at most (keep above the historic average) {l} units of {x}. Order {y} starting at {u} units.',[(0,0),(1,1)])],
 'forward_backward': [
    ('{x} has a floor of {l} units, and {u} units is the upper limit for {y}.',[(0,1),(1,0)]),
    ('{x} has a ceiling of {l} units, and {u} units is the lower limit for {y}.',[(0,0),(1,1)])],
 'implicit_participles': [
    ('{x} uses at least {l} units, and {y}, capped by storage, takes {u} units at most.',[(0,1),(1,0)]),
    ('{x} uses at most {l} units, and {y}, mandated by supply rules, takes {u} units at least.',[(0,0),(1,1)])]
}

def make():
    rng=Random(477);rows=[];groups=defaultdict(list)
    names=['frames','tiles','trays','pumps','seats','rings','lamps','blocks','pages','bolts','pipes','ropes','pots','labels','boards','gauges','cups','filters','plates','desks','stoves','keys','gates','spools']
    for fam,templates in FAMILIES.items():
        for j in range(24):
            x,y=rng.sample(names,2);l,u=rng.sample(range(11,99),2)
            pair=[]
            for k,(s,labels) in enumerate(templates):
                txt=s.format(x=x,y=y,l=l,u=u)
                for i,z in labels:
                    a=[l,u][i]
                    pair.append(len(rows))
                    rows.append((f'{fam}_{j}_{k}',tokenize(txt),find_anchor(txt,f'{a} units'),z,fam))
            groups[fam].append(pair)
    return rows,groups

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads)
    _,data=build(a.train)
    phrase_counts=defaultdict(Counter)
    for _,_,cs in data['train']:
        for _,y,_,_,phrase,_ in cs:
            phrase_counts[tuple(t[0].casefold() for t in lex(phrase))][y]+=1
    mapping={k:next(iter(v)) for k,v in phrase_counts.items() if len(v)==1 and k}
    rows,groups=make()
    def reference(t,i):
        seq=[(abs(st-i),-len(p),st,y) for p,y in mapping.items()
             for st in range(len(t)-len(p)+1) if tuple(t[st:st+len(p)])==p]
        return min(seq)[-1] if seq else 0
    out={}
    def pack(name,ps):
        out[name]={'metrics':scores(rows,ps),'all_four_anchors_correct_by_family':
            {k:sum(all(rows[i][3]==ps[i] for i in g) for g in gs) for k,gs in groups.items()}}
    pack('training_nearest_cue',[reference(t,i) for _,t,i,_,_ in rows])
    for seed in (47,83):
        for arm in ('direct','span'):
            name=f'v247-nl4opt-{arm}-{seed}'
            meta=json.loads(Path(f'reports/v247/{name}.json').read_text())
            ck=gzip.decompress(Path(f'reports/v247/{name}.pt.gz').read_bytes())
            import hashlib
            assert hashlib.sha256(ck).hexdigest()==meta['weight_sha']
            m=torch.load(io.BytesIO(ck),map_location='cpu',weights_only=True)
            v=m['vocab'];net=N(v);net.load_state_dict(m['state']);net.eval()
            with torch.inference_mode():pack(name,batchpred(net,v,rows))
    atomic(a.out,dict(route='controlled_attachment_scope_only',anchors=len(rows),pairs_per_family=24,
        families=list(FAMILIES),results=out,notes='Original authored controls; re-used lexical objects and templates are not independent human data. All weights and source-derived phrase mapping frozen. The task supplies candidate numeric anchor. Carefully gated qualifier ambiguity did not define labels here.'))
if __name__=='__main__':main()

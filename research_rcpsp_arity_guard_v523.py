"""Identify the lost-successor template and test a fail-closed arity guard."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile
from string import Formatter
from collections import Counter
from itertools import combinations
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_milestone_v520 import PSP,STRUCTS,canonical,grammar,render,align,norm,readings
from research_rcpsp_dropped_edges_v518 import can_succ,named
SOURCE='a4a18f2135d3628fc1351d052c07fd4c9f9a0be067517ee04388060b826d55b0'

def bad_slots(templates):
    return [i for i,s in enumerate(templates) if 'successor_list' not in {k for _,k,_,_ in Formatter().parse(s) if k}]
def multi_render(t,p,s,fail_closed=True):
    if len(set(s))!=len(s) or not s:raise ValueError('invalid successor names')
    if fail_closed and len(s)>1 and bad_slots([t]):raise ValueError('multiple children need a list placeholder')
    return t.format(predecessor=p,successor=s[0],successor_lower=s[0].lower(),successor_list=', '.join(s[:-1])+(' and ' if len(s)>1 else '')+s[-1])
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True)
    p.add_argument('--zip',type=Path,required=True);p.add_argument('--structs',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    ob=json.loads(content(a.structs,STRUCTS));render_source=content(a.source,SOURCE).decode()
    # Inspect pinned source for intent without evaluating it.
    assert re.search(r'"successor_lower"\s*:\s*successor_names\[0\]\.lower\(',render_source)
    assert re.search(r'"successor_list"\s*:\s*oxford_join\(successor_names\)',render_source)
    mm=ob['precedence']['multi'];bad=bad_slots(mm);assert bad==[0]
    full=[x for i,x in enumerate(mm) if i not in bad]
    good=0;rejected=0; tests=0
    vocab=['Amber sample','Blue tray','Cedar work order','Diagonal check','Envelope set']
    for k in range(2,6):
        for ns in combinations(vocab,k):
            for tpl in mm:
                tests+=1
                try:s=multi_render(tpl,'Control parent',list(ns))
                except ValueError:rejected+=1;continue
                assert all(named(s,norm(n)) for n in ns);good+=1
            s=multi_render(mm[0],'Control parent',list(ns),fail_closed=False)
            assert named(s,norm(ns[0])) and all(not named(s,norm(n)) for n in ns[1:])
    assert tests==good+rejected
    g=grammar(ob);content(a.zip,PSP)
    R=[r for r in map(json.loads,content(a.bench,SHA).splitlines()) if r['source_family']=='RCPSP-SM' and r['source_instance'].startswith('j30')]
    count=Counter(); unresolved=[]
    with ZipFile(a.zip) as z:
        for d in R:
            name=d['source_instance'];raw=z.read(name);C=canonical(raw);v,why=render(d['problem_text'],g);assert v and not why
            h,why=align(C,v);assert h and not why
            ok,other,lost,resources,mp,E=h
            if not lost:continue
            assert not other
            rev={v:n for n,v in mp.items()};successors=can_succ(raw)
            text=[norm(q) for q in d['problem_text'].splitlines()]
            # Exclude non-precedence lines from cooccurrence; certain proper names include a resource name.
            clauses=[l for l in text if readings(l,g['edge'])]
            for u,w in C[2]-E:
                count['lost']+=1;k=successors[u]
                line=norm(multi_render(mm[0],rev[u],[rev[i] for i in k],fail_closed=False))
                if len(k)>1 and w in k[1:] and line in clauses and all(not (named(z0,rev[u]) and named(z0,rev[w])) for z0 in clauses):
                    count['consistent_with_first_child_template']+=1
                else:unresolved.append((name,u,w))
    assert count['lost']==136
    atomic(a.out,dict(route='rcpsp_multi_successor_cardinality_guard',template_count=len(mm),unsafe_template_indices=bad,
      adversarial_render_cases=tests,accepted_complete_variants=good,rejected_truncating_variants=rejected,
      document_signature_counts=count,unresolved=unresolved,
      notes='Static check and controlled renderer, not a change to the benchmark. All outgoing edges must be preserved by rendering and validated against input graph; missing text edges must never be guessed without a trusted numeric root.'))
if __name__=='__main__':main()

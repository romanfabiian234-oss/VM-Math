"""Pin author's FOLIO v0.0 and count truly candidate scope cases, without training."""
import argparse,hashlib,json,re
from pathlib import Path
from collections import Counter
from experiment_queue import atomic
from research_schedbench_binding_v510 import content
TRAIN='008d34b750d31fa7f014e953228adf4db81ec34bbda9e7f67c96c60438d1e6b2'
VALID='6922c988ef10987bd6545568ee8e63e897af80994591fa20539767da58f8e3d1'
LICENSE='da89f9867822be4b8adb1e601d9e9226c195016c6508015eb7593e68ead0c98a'
def norm(s): return ' '.join(re.findall(r'\w+',s.lower()))
def facts(q):
    return frozenset(norm(x) for x in q['premises'])
def scope(q):
    n=''.join(q.split())
    # Scope candidate only: syntactic scouts are not an exact grammar.
    pairs=re.findall(r'([∀∃])[a-z](?:\.*\(*)?([∀∃])[a-z]',n)
    atoms=re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\(([^()]*)\)',q)
    ns=[len(p.split(',')) for p in atoms if p.strip()]
    return dict(quantifiers=q.count('∃')+q.count('∀'),mixed_adjacent=any(x!=y for x,y in pairs),
       has_both='∃' in q and '∀' in q,arity=max(ns,default=0),maybe_equality='=' in q)
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
    content(a.source/'train.jsonl',TRAIN);content(a.source/'validation.jsonl',VALID);content(a.source/'LICENSE',LICENSE)
    license=(a.source/'LICENSE').read_text()
    assert 'Attribution-ShareAlike 4.0 International' in license
    train=[json.loads(x) for x in (a.source/'train.jsonl').read_text().splitlines()]
    val=[json.loads(x) for x in (a.source/'validation.jsonl').read_text().splitlines()]
    prior={facts(x) for x in train}
    words={w for R in train for q in [*R['premises'],R['conclusion']] for w in [norm(q)]}
    out={}
    for name,rows in [('train',train),('validation',val)]:
        C=Counter();roots=set();sroot=set()
        for r in rows:
            x=facts(r);roots.add(x)
            P=[scope(v) for v in r['premises-FOL']];H=scope(r.get('conclusion-FOL',''))
            C['rows']+=1;C['labels_'+r['label']]+=1;C['has_formal_conclusion']+='conclusion-FOL' in r
            C['matched_text_formula_counts']+=len(P)==len(r['premises'])
            C['has_relational_atom']+=max(y['arity'] for y in [H,*P])>1
            C['monadic_without_equality_scout']+=all(y['arity']<=1 and not y['maybe_equality'] for y in [H,*P])
            C['mixed_prefix_scout']+=any(y['mixed_adjacent'] for y in [H,*P])
            C['both_quantifiers_some_formula']+=any(y['has_both'] for y in [H,*P])
            significant=any(y['mixed_adjacent'] and y['arity']>=2 for y in [H,*P])
            C['mixed_prefix_and_relation_same_formula']+=significant
            if significant:sroot.add(x)
            if name=='validation':
                C['exact_training_story_overlap']+=x in prior
                C['conclusion_reused_as_any_sentence']+=norm(r['conclusion']) in words
        out[name]=dict(counts=C,distinct_story_roots=len(roots),distinct_mixed_relational_scope_roots=len(sroot))
    atomic(a.out,dict(route='expert_fol_natural_scope_candidate_gate',splits=out,
      scope='Pinned official FOLIO v0.0 only, repository CC BY-SA 4.0. In this release train omits conclusion-FOL; train scope counts cover premises only. Broad token counts are not proof or a guarantee that surface and formula match. No data texts exported, no fit. Next verify exact quantifier scopes formally and inspect benign independent roots only.'))
if __name__=='__main__':main()

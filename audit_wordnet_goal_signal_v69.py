"""Frozen graph feasibility only: lexical edges are not an arithmetic solver."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_fixed_word_overlap_v60 import STOP,RADIUS
from neural_transfer_story import tokenize
from experiment_queue import atomic
from vm_wordnet_relation_data_v68 import _index,SOURCE_SHA256


def match_size(source,target,links):
    owners={}
    def move(x,seen):
        for y in target:
            if y in seen or not links(x,y):continue
            seen.add(y)
            if y not in owners or move(owners[y],seen):
                owners[y]=x
                return True
        return False
    return sum(move(x,set()) for x in source)


def visible(prompt,senses):
    words,indices,groups,q,*_=tokenize(prompt)
    def tok(inds):
        return tuple(sorted({words[i] for i in inds if words[i].isalpha() and words[i].isascii() and words[i] not in STOP}))
    query=tok(range(q,len(words)))
    scopes=[tok(j for j in range(max(0,p-RADIUS),min(len(words),p+RADIUS+1))
      if j<q and groups[j]==groups[p]) for p in indices]
    output={}
    for mode in ('literal','unique_sense','all_shared_senses'):
        def related(x,y):
            if x==y:return True
            if mode=='literal':return False
            a,b=senses.get(x,frozenset()),senses.get(y,frozenset())
            if mode=='unique_sense' and (len(a)!=1 or len(b)!=1):return False
            return bool(a&b)
        scores=[]
        for window in scopes:
            n=match_size(window,query,related)
            scores.append(Fraction(n,max(1,len(window)+len(query)-n)))
        best=max(scores,default=0)
        winners=[i for i,v in enumerate(scores) if v==best and best>0]
        output[mode]=winners[0] if len(winners)==1 else None
    return output


def aggregate(rows,senses):
    raw=[visible(r['prompt'],senses) for r in rows]
    stats=defaultdict(Counter);groups=defaultdict(list)
    for r,p in zip(rows,raw,strict=True):
        for mode,ptr in p.items():
            correct=ptr==r['final_number_index']
            metrics=dict(rows=1,predicted=ptr is not None,correct=correct)
            stats[mode].update(metrics)
            if 'lexical_trap' in r:stats[mode+(':trap' if r['lexical_trap'] else ':clean')].update(metrics)
            if 'pair_id' in r:groups[mode,r['pair_id']].append((ptr,correct))
    for (mode,_),pair in groups.items():
        if len(pair)!=2:raise ValueError('invalid matched diagnostic group')
        a,b=pair
        stats[mode+':pairs'].update(rows=1,both_correct=a[1] and b[1],both_predicted=a[0] is not None and b[0] is not None)
    return stats


def run(a):
    from vm_final_action_svamp_v55 import holdout_rows
    c,w=process_time(),perf_counter()
    senses,*_=_index(str(a.source.resolve()))
    evals={
      'direct_v58':('vm_final_action_clause_v58_independent.json','9424cd8fa9f9e76e6bebad90cf72b03b0eee313bd3e37549734b0d690967a9b6'),
      'paraphrase_v61':('vm_paired_final_goal_v61_independent.json','82e560aa732da522b13e8dbb6a1bedb51f32dd0c825c0e47fe863acda35327cf'),
      'trap_v62':('vm_lexical_calibrated_goal_v62_independent.json','01e867f9318eb64c07e8618479e45dbe7a36746ed5999decfcdd621fc47745af'),
      'crossed_v64':('vm_counterbalanced_final_goal_v64_independent.json','5a4d0faefb889151fc2ef10e5ebde684db65f86c94015a3b119f79117f3a9392')}
    results={}
    for scope,(f,h) in evals.items():
        b=(Path('tests/fixtures')/f).read_bytes()
        if sha256(b).hexdigest()!=h:raise ValueError('unexpected historical contrast files')
        results[scope]=aggregate(json.loads(b)['items'],senses)
    results['released_svamp']=aggregate(holdout_rows(),senses)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=results,wordnet_sha256=SOURCE_SHA256,source_licence="CC BY 4.0 Open English WordNet 2024 / Princeton WordNet",
        cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        methodology="fixed literal, unique-sense or unrestricted shared-synset maximum one-to-one lexical matching; ties refused. No model, arithmetic, true prefixes, training or posthoc weights."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

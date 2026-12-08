"""Assess frozen lexical embeddings on unused in-vocabulary edges and independent hard negatives."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

from experiment_queue import atomic

INDEPENDENT_SHA="f0fdd6a0c790811d7eec87aa18bb83fe7a8156c2385e1b6fe6cc81cc111878d3"


def known_edge_holdout(seed,source,train):
    from vm_wordnet_relation_data_v68 import _index,_native,_pair,POS
    senses,links,lex,native,_,pools,_=_index(str(source.resolve()))
    used={_pair(r['left'],r['right']) for r in train};known={w for a in used for w in a}
    pools={p:sorted(w for w in pool if w in known) for p,pool in pools.items()}
    options=[(a,b,next(p for p in POS if p in pos)) for (a,b),pos in sorted(native.items()) if pos and a in known and b in known and (a,b) not in used]
    rng=Random(f'vm-math-v68-known-unused-pairs/{seed}');rng.shuffle(options)
    out=[]; el={}; counts=Counter()
    for anchor,match,pos in options:
        if len(out)>=400:break
        if rng.randrange(2):anchor,match=match,anchor
        for _ in range(40):
            neg=rng.choice(pools[pos]);k=_pair(anchor,neg)
            if abs(len(neg)-len(match))>1 or k in used or k in el or _native(anchor,neg,senses,links,lex,native):
                continue
            if _pair(anchor,match) in el:raise ValueError("unused positive reused")
            el[k]=0;el[_pair(anchor,match)]=1
            out.append(dict(anchor=anchor,synonym=match,negative=neg,pos=pos,category='in_vocab_unused_edge'));counts[pos]+=1;break
    if len(out)<100:raise ValueError("insufficient known-word, unseen-edge support")
    return out,dict(positive_candidates=len(options),sampled=len(out),by_pos=counts,
                    exact_overlap_with_fit=len(used&set(el)))


def score(records,m,known):
    import torch
    from neural_wordnet_relation_v68 import collate
    outcomes=Counter(); sums=Counter()
    with torch.inference_mode():
        for start in range(0,len(records),64):
            r=records[start:start+64]
            pair=[q for x in r for q in ((x['anchor'],x['synonym']),(x['anchor'],x['negative']))]
            z=m(**collate(pair,known_words=known)).tolist()
            for j,x in enumerate(r):
                a,b=z[2*j:2*j+2]
                overlap=sum(x[k] in known for k in ('anchor','synonym','negative'))
                stats=dict(rows=1,synonym_above_negative=a>b,scores_equal=a==b,
                    both_classes_correct=a>0 and b<=0,positive_correct=a>0,negative_correct=b<=0)
                for k in ('all',f'known_words:{overlap}',f'pos:{x["pos"]}',f'category:{x["category"]}'):
                    if k not in outcomes:outcomes[k]=Counter()
                    outcomes[k].update(stats); sums[k]+=a-b
    for k,v in outcomes.items():v['summed_positive_minus_negative_score']=sums[k]
    return outcomes


def run(a):
    import torch
    from neural_wordnet_relation_v68 import known_token_set
    from train_wordnet_relation_v68 import load_model
    from vm_wordnet_relation_data_v68 import training_rows,_pair
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    m,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed or cfg['arm']!=a.arm:raise ValueError("incorrect frozen fit")
    raw=training_rows(a.seed,parents=cfg['train_parents'],source=a.source)
    known=known_token_set(w for r in raw for w in (r['left'],r['right']))
    pairs={_pair(r['left'],r['right']) for r in raw}
    hold,receipt=known_edge_holdout(a.seed,a.source,raw)
    b=a.fixture.read_bytes()
    if sha256(b).hexdigest()!=INDEPENDENT_SHA:raise ValueError("changed independent lexical judgements")
    authored=json.loads(b)['triplets']
    if len(authored)!=32 or len({r['id'] for r in authored})!=32:raise ValueError("unexpected independent sample")
    disjoint=[r for r in authored if _pair(r['anchor'],r['synonym']) not in pairs and _pair(r['anchor'],r['negative']) not in pairs]
    metrics=dict(known_word_unused_wordnet_edges=score(hold,m,known),independent_all_descriptive=score(authored,m,known))
    metrics['independent_no_exact_pair_overlap']=score(disjoint,m,known) if disjoint else {}
    receipt['independent_disjoint_count']=len(disjoint)
    receipt['independent_excluded_for_training_overlap']=len(authored)-len(disjoint)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=metrics,coverage=receipt,source_sha256=cfg['source_sha256'],fixture_sha256=INDEPENDENT_SHA,
         weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
         description="known-word set reconstructed using TRAIN only; no description/sense given to the model. Unannotated edges are not guaranteed antonyms."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ('source','weights','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('true','shuffled'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

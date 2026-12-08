"""Assess whether the frozen lexical train sample contains enough connecting synonym evidence."""
from argparse import ArgumentParser
from collections import Counter,defaultdict,deque
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_word_relation_transfer_v68 import known_edge_holdout,INDEPENDENT_SHA
from experiment_queue import atomic
from vm_wordnet_relation_data_v68 import training_rows,_pair,SOURCE_SHA256


def graph(rows):
    g=defaultdict(set); seen=set()
    for r in rows:
        a,b=r["left"],r["right"];seen.update((a,b))
        if r['label']==1:g[a].add(b);g[b].add(a)
    sizes=Counter();seen_step=set()
    for a in g:
        if a in seen_step:continue
        queue=[a];seen_step.add(a);size=0
        while queue:
            n=queue.pop();size+=1
            for nxt in g[n]:
                if nxt not in seen_step:seen_step.add(nxt);queue.append(nxt)
        sizes[size]+=1
    return g,seen,dict(vocab=len(seen),occurred_in_any_positive=len(g),negative_only=len(seen)-len(g),
       singleton_positive_neighbors=sum(len(a)==1 for a in g.values()),
       positive_component_size_histogram=dict(sizes),max_positive_component=max(sizes,default=0))


def path(g,a,b):
    known={a};q=deque([(a,0)])
    while q:
        x,d=q.popleft()
        if x==b:return d
        if d==3:continue
        for y in g.get(x,()):
            if y not in known:known.add(y);q.append((y,d+1))
    return None


def score(rows,g,seen):
    c=Counter()
    for r in rows:
        a,b,n=(r[k] for k in ('anchor','synonym','negative'))
        p,q=path(g,a,b),path(g,a,n)
        c.update(rows=1,all_words_known=len(seen.intersection((a,b,n)))==3,
          both_target_words_have_positive_training_degree=a in g and b in g,
          positive_with_evidence=p is not None,negative_with_evidence=q is not None,
          positive_directly_seen=p==1,negative_directly_seen=q==1,
          unique_correct_preference=p is not None and (q is None or p<q),
          unique_wrong_preference=q is not None and (p is None or q<p),
          nonabstention=p!=q)
    return c


def run(a):
    c,w=process_time(),perf_counter()
    b=a.fixture.read_bytes()
    if sha256(b).hexdigest()!=INDEPENDENT_SHA:raise ValueError("independent lexical scope changed")
    fixture=json.loads(b)['triplets'];out={}
    for s in (37,83):
        train=training_rows(s,parents=5000,source=a.source)
        g,seen,geometry=graph(train)
        legal,scope=known_edge_holdout(s,a.source,train)
        known={_pair(r['left'],r['right']) for r in train}
        new=[r for r in fixture if _pair(r['anchor'],r['synonym']) not in known and _pair(r['anchor'],r['negative']) not in known]
        detail=score(legal,g,seen)
        if detail['positive_directly_seen'] or detail['negative_directly_seen']:raise ValueError("unseen-edge contract broken")
        out[str(s)]=dict(geometry=geometry,wordnet_known_words_unused_pair=detail,independent_exact_pair_disjoint=score(new,g,seen))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=out,source_sha256=SOURCE_SHA256,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
        scope="At most three graph hops using observed positive training edges only, no learning and no external learned embeddings. Path connectivity is not semantic equivalence."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ('source','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())

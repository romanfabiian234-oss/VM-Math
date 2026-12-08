"""Raw-only atomic source/target/query head audit; no planning or arithmetic."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time

from audit_neural_transfer_story import DECIMAL

TOKEN=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]",re.UNICODE)


def checked(row):
    text=row["text"]
    if not isinstance(text,str) or not 1<=len(text)<=1400:
        raise ValueError("invalid raw sentence")
    tokens=[m[0] for m in TOKEN.finditer(text.lower())]
    endings=[i for i,x in enumerate(tokens[:-1]) if x in (".","!","?","\n")]
    limit=endings[-1]+1 if endings else 0
    usable={i for i,t in enumerate(tokens[:limit]) if any(c.isalpha() for c in t)}
    numbers=[i for i,t in enumerate(tokens) if DECIMAL.fullmatch(t)]
    j=row["event_number_index"]
    def arr(seq,required=False):
        if (not isinstance(seq,list) or (required and not seq) or
                any(type(i) is not int or i not in usable for i in seq) or len(seq)!=len(set(seq))):
            raise ValueError("private key must point to narrative alphabetic tokens")
        return set(seq)
    q=arr(row["question"],True)
    src,dst=(row[k] for k in ("source","target"))
    if (not 1<=len(numbers)<=16 or type(j) is not int or not 0<=j<len(numbers) or
            not isinstance(src,list) or not isinstance(dst,list) or
            len(src)!=len(numbers) or len(dst)!=len(numbers) or numbers[j]>=limit):
        raise ValueError("private frames must align with visible numeric positions")
    s,d=[arr(v,i==j) for i,v in enumerate(src)],[arr(v,i==j) for i,v in enumerate(dst)]
    if any(x&y for x,y in zip(s,d,strict=True)):
        raise ValueError("source and target labels physically overlap")
    if any((x or y) and i!=j for i,(x,y) in enumerate(zip(s,d,strict=True))):
        raise ValueError("atomic panel expects exactly one labeled physical event")
    return text,q,s,d,j,usable


def evaluate_frames(rows,scorer):
    ids=set();counts=defaultdict(Counter);parents=defaultdict(list);detail=[]
    for row in rows:
        uid,pid,f=row["id"],row["parent"],row["family"]
        if uid in ids or any(not isinstance(x,str) for x in (uid,pid,f)):
            raise ValueError("invalid duplicate fixture identity")
        ids.add(uid)
        text,q,src,dst,j,allowed=checked(row)
        w,c=perf_counter(),process_time()
        output=scorer(text)  # exact forward whitelist: *only* raw text
        elapsed,cpu=perf_counter()-w,process_time()-c
        ap=output["query"];s=output["source"];t=output["target"]
        if (not isinstance(s,(list,tuple)) or not isinstance(t,(list,tuple))
                or len(s)!=len(src) or len(t)!=len(dst)
                or any(type(v) is not int or v not in allowed for v in (ap,*s,*t))):
            raise ValueError("predicted actor outside public narrative mask")
        qhit=ap in q
        a=s[j] in src[j];b=t[j] in dst[j];both=a and b
        swapped=s[j] in dst[j] and t[j] in src[j]
        whole=qhit and both
        for k in ("total",f):
            counts[k].update(rows=1,query=qhit,source=a,target=b,both=both,
                             whole=whole,endpoint_swap=swapped,
                             wall_seconds=elapsed,cpu_seconds=cpu)
        parents[pid].append((qhit,both,whole,f))
        detail.append(dict(id=uid,parent=pid,family=f,query_hit=qhit,source_hit=a,target_hit=b,
                           both_hit=both,whole=whole,endpoint_swap=swapped,physical_number=j))
    paired={}
    for p,v in parents.items():
        if len(v)!=2 or v[0][3]!=v[1][3]:
            raise ValueError("expected exactly two matched variants in each atomic parent")
        x,y=v
        z=dict(query=x[0] and y[0],both=x[1] and y[1],whole=x[2] and y[2],family=x[3])
        paired[p]=z
        for k in ("total",x[3]):
            counts[k].update(pairs=1,query_pairs=z["query"],frame_pairs=z["both"],full_pairs=z["whole"])
    return dict(results=counts,parents=paired,details=detail)


def run(a):
    c,w=process_time(),perf_counter()
    data=a.fixture.read_bytes()
    if len(data)>1_000_000 or sha256(data).hexdigest()!=a.fixture_sha:
        raise ValueError("atomic fixture digest differs")
    pack=json.loads(data);rows=pack["rows"] if isinstance(pack,dict) else pack
    if len(rows)!=a.expected_rows:
        raise ValueError("unexpected atomic fixture count")
    import torch
    from neural_transfer_story_frames import collate
    if getattr(a,"router_version",6)==16:
        from train_neural_transfer_story_raw_pairs_v16 import load_model
    elif getattr(a,"router_version",6)==15:
        from train_neural_transfer_story_antisymmetric_v15 import load_model
    elif getattr(a,"router_version",6)==14:
        from train_neural_transfer_story_factorized_v14 import load_model
    elif getattr(a,"router_version",6)==11:
        from train_neural_transfer_frames_replay_v11 import load_model
    elif getattr(a,"router_version",6)==10:
        from train_neural_transfer_frames_renaming_v10 import load_model
    elif getattr(a,"router_version",6)==9:
        from train_neural_transfer_frames_semantic_v9 import load_model
    elif getattr(a,"router_version",6)==7:
        from train_neural_transfer_frames_syntax_v7 import load_model
    else:
        from train_neural_transfer_story_frames import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    model,cfg=load_model(a.weights)
    if cfg["seed"]!=a.seed:raise ValueError("wrong matched frame seed")
    def scorer(text):
        with torch.inference_mode():
            raw=model(**collate([text]))
        n=len(DECIMAL.findall(text))
        names=("query_logits","source_logits","target_logits")
        if any(not torch.isfinite(raw[k]).all() for k in names):
            raise ValueError("nonfinite frame logits")
        return dict(query=int(raw["query_logits"][0].argmax()),
                    source=raw["source_logits"][0,:n].argmax(-1).tolist(),
                    target=raw["target_logits"][0,:n].argmax(-1).tolist())
    z=evaluate_frames(rows,scorer)
    z.update(seed=a.seed,config=cfg,fixture_sha256=a.fixture_sha,
             weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
             methodology="atomic visible participant heads only; no learned arithmetic or exact answer used")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            tmp=Path(f.name);json.dump(z,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(tmp,a.out)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    print(json.dumps({"seed":a.seed,"results":z["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--router-version",type=int,choices=(6,7,9,10,11,14,15,16),default=6)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha",required=True)
    p.add_argument("--expected-rows",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())

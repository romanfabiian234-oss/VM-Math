"""Raw-story evaluation for participant-frame supervision; auxiliary spans offline."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time

from audit_neural_transfer_story import DECIMAL,assess_stories,weak_heuristic
from audit_neural_transfer_story_local import assess_local


def span_metrics(key,pred):
    if not isinstance(key,dict) or not isinstance(pred,dict):
        raise ValueError("invalid offline span inventory")
    query=key["query_tokens"]
    frames=key["frames"]
    limit=pred["story_tokens"]
    def valid(ts):
        return (isinstance(ts,(list,tuple)) and bool(ts) and len(set(ts))==len(ts)
                and all(type(i) is int and 0<=i<limit for i in ts))
    if not valid(query) or not isinstance(frames,list):
        raise ValueError("span labels must be nonempty narrative token sets")
    result=Counter(rows=1,query_hit=pred["query"] in query)
    for item in frames:
        j,a,b=item["physical_number"],item["source_tokens"],item["target_tokens"]
        if (type(j) is not int or not 0<=j<len(pred["source"]) or not valid(a) or not valid(b)
                or set(a)&set(b)):
            raise ValueError("invalid physical event span labels")
        src=pred["source"][j] in a
        dst=pred["target"][j] in b
        result.update(frames=1,source_hit=src,target_hit=dst,both_hit=src and dst)
    result["whole_row_hit"]=int(result["query_hit"]==1 and result["both_hit"]==result["frames"])
    return result


def assess_frames(rows,scorer,executor,*,gate="enforce"):
    captured=[]
    def visible(text,*,require_answerable):
        assigned,spans=scorer(text,require_answerable=require_answerable)
        captured.append(spans)
        return assigned
    report=assess_local(rows,visible,executor,gate=gate)
    spans=defaultdict(Counter)
    for row,r,pred in zip(rows,report["details"],captured,strict=True):
        key=row.get("span_key")
        if key is not None:
            z=span_metrics(key,pred)
            for g in ("total","family:"+row["family"]):
                spans[g].update(z)
            r["offline_frame_hits"]=dict(z)
    report["offline_frame_span_diagnostic"]=spans
    return report


def run(a):
    w,c=perf_counter(),process_time()
    if a.fixture:
        raw=a.fixture.read_bytes()
        if len(raw)>1_000_000 or sha256(raw).hexdigest()!=a.fixture_sha:
            raise ValueError("sealed independent frame panel digest changed")
        parsed=json.loads(raw)
        rows=parsed["rows"] if isinstance(parsed,dict) else parsed
        if len(rows)!=a.expected_rows:
            raise ValueError("incorrect frame row count")
        digest=a.fixture_sha
    else:
        from vm_neural_transfer_story_frame_data import development_rows
        rows=development_rows(a.seed,parents=a.parents)
        digest=sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()

    import torch
    from neural_transfer_story import execute_plan,tokenize
    from train_neural_hidden_rule_ordinal_atoms import load_model as load_executor
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    arithmetic,ecfg=load_executor(a.executor)
    def execute(text,p):return execute_plan(arithmetic,text,p)

    cfg=None
    if a.mode=="model":
        from neural_transfer_story_frames import choose,collate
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
        net,cfg=load_model(a.weights)
        if cfg["seed"]!=a.seed:raise ValueError("wrong matched frame seed")

        def score(text,*,require_answerable):
            with torch.inference_mode():
                batch=collate([text])
                logits=net(**batch)
                n=len(DECIMAL.findall(text))
                a=choose(logits,num_count=n,require_answerable=require_answerable)
                t=tokenize(text)[3]
                q=logits["query_logits"][0]
                src=logits["source_logits"][0,:n]
                dst=logits["target_logits"][0,:n]
                return a,dict(query=int(q.argmax()),source=src.argmax(-1).tolist(),
                              target=dst.argmax(-1).tolist(),story_tokens=t)

        result=assess_frames(rows,score,execute,gate=a.answerability)
    else:
        result=assess_stories(rows,weak_heuristic if a.mode=="heuristic" else None,execute,mode=a.mode)
    result.update(mode=a.mode,seed=a.seed,fixture_sha256=digest,config=cfg,executor_config=ecfg,
                  executor_sha256=sha256(a.executor.read_bytes()).hexdigest(),
                  weights_sha256=sha256(a.weights.read_bytes()).hexdigest() if a.weights else None,
                  wall_seconds=perf_counter()-w,cpu_seconds=process_time()-c,
                  methodology="matched raw text and fixed learned execution; frame token keys read only after inference")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            temp=Path(f.name);json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(temp,a.out)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)
    print(json.dumps({"mode":a.mode,"seed":a.seed,"complete_pairs":result["complete_pairs"],
                      "results":result["results"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--router-version",type=int,choices=(6,7,9,10,11,14,15,16),default=6)
    p.add_argument("--weights",type=Path)
    p.add_argument("--executor",type=Path,required=True)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--mode",choices=("model","known","heuristic"),required=True)
    p.add_argument("--answerability",choices=("enforce","ignore"),default="enforce")
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    if bool(a.weights)!=(a.mode=="model") or (a.fixture and not(a.fixture_sha and a.expected_rows)):
        p.error("checkpoint/fixture seal incompatible with selected arm")
    run(a)

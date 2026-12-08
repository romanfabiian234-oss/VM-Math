"""Dev-only actor renaming counterfactuals; model sees only raw English."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time


def _rows(x):
    if isinstance(x,tuple): x=x[0]
    return x["rows"] if isinstance(x,dict) else x


def _reference(r):
    p=r.get("plan",r.get("gold_plan",r.get("expected_plan")))
    ok=r.get("answerable",r.get("supported",p is not None))
    if (p is not None and (not isinstance(p,(list,tuple)) or len(p)!=5
                           or any(type(i) is not int for i in p))) or bool(ok)!=(p is not None):
        raise ValueError("invalid gold plan/status")
    return bool(ok),list(p) if p is not None else None


def _renaming(a,b):
    from neural_transfer_story import tokenize
    x,n,seg,q0,_=tokenize(a);y,m,seg2,q1,_=tokenize(b)
    if len(x)!=len(y) or (n,seg,q0)!=(m,seg2,q1):
        raise ValueError("rename changed physical positions")
    pairs={(p,q) for p,q in zip(x,y) if p!=q}; h=dict(pairs)
    if (not pairs or any(not(p.isalpha() and q.isalpha()) for p,q in pairs)
            or len(h)!=len(pairs) or len(set(h.values()))!=len(h)
            or [h.get(p,p) for p in x]!=y):
        raise ValueError("not a consistent one-to-one lexical substitution")
    return len(h)


def _infer(texts,model):
    import torch
    from neural_transfer_story import tokenize
    from neural_transfer_story_frames import collate,choose
    out=[]
    with torch.inference_mode():
        for start in range(0,len(texts),24):
            strings=texts[start:start+24];z=model(**collate(strings))
            if any(not torch.isfinite(t).all() for t in z.values()):
                raise ValueError("nonfinite inference logits")
            for i,text in enumerate(strings):
                n=len(tokenize(text)[1]);r=choose(z,n,row=i)
                out.append(dict(plan=r["plan"],answerable=r["predicted_answerable"],
                                question=int(z["query_logits"][i].argmax()),
                                source=z["source_logits"][i,:n].argmax(-1).tolist(),
                                target=z["target_logits"][i,:n].argmax(-1).tolist()))
    return out


def _frames(row,pred):
    lf=row.get("frame_targets",row.get("frames"))
    if not isinstance(lf,dict):return {}
    count={}
    q=lf.get("question",lf.get("query",[]))
    if q:count.update(query_count=1,query_hit=int(pred["question"] in q))
    for role in ("source","target"):
        entries=lf.get(role,[])
        if entries:
            if len(entries)!=len(pred[role]):
                raise ValueError("frame labels do not match physical numeral count")
            flags=[j in ii for j,ii in zip(pred[role],entries) if ii]
            count.update({role+"_count":len(flags),role+"_hit":sum(flags)})
    return count


def evaluate(model,fixed,diverse):
    fixed,diverse=_rows(fixed),_rows(diverse)
    if not fixed or len(fixed)!=len(diverse):raise ValueError("mismatched dev sizes")
    # Access only raw text until BOTH inference passes have completed.
    tx=[r["text"] for r in fixed];ty=[r["text"] for r in diverse]
    renames=[_renaming(a,b) for a,b in zip(tx,ty)]
    x,y=_infer(tx,model),_infer(ty,model)
    totals=Counter();parents=defaultdict(list);details=[]
    for i,(a,b,p,q) in enumerate(zip(fixed,diverse,x,y)):
        left,right=_reference(a),_reference(b)
        if left!=right or {k:v for k,v in a.items() if k!="text"}!={k:v for k,v in b.items() if k!="text"}:
            raise ValueError("rename changed physical gold or row")
        parent=a.get("parent",str(i))
        if parent!=b.get("parent",str(i)):raise ValueError("rename changed parent")
        ok,plan=left
        same=p["plan"]==q["plan"]
        px=p["answerable"]==ok and (not ok or p["plan"]==plan)
        py=q["answerable"]==ok and (not ok or q["plan"]==plan)
        f=dict(rows=1,supported_pairs=int(ok),plan_invariant=int(same),
               supported_plan_invariant=int(ok and same),
               answerability_invariant=int(p["answerable"]==q["answerable"]),
               query_pointer_invariant=int(p["question"]==q["question"]),
               source_pointer_vector_invariant=int(p["source"]==q["source"]),
               target_pointer_vector_invariant=int(p["target"]==q["target"]),
               all_actor_heads_invariant=int(all(p[k]==q[k] for k in ("question","source","target"))),
               both_correct=int(px and py),both_wrong=int(not px and not py),one_correct=int(px!=py),
               supported_both_plan_correct=int(ok and p["plan"]==plan and q["plan"]==plan),
               supported_both_plan_wrong=int(ok and p["plan"]!=plan and q["plan"]!=plan),
               wrong_but_plan_invariant=int(ok and same and p["plan"]!=plan),
               fixed_correct=int(px),diverse_correct=int(py))
        totals.update(f)
        ax,ay=_frames(a,p),_frames(b,q)
        if any(ax.get(k,0)!=ay.get(k,0) for k in ("query_count","source_count","target_count")):
            raise ValueError("frame supervision changed under rename")
        totals.update({f"fixed_{k}":v for k,v in ax.items()})
        totals.update({f"diverse_{k}":v for k,v in ay.items()})
        parents[parent].append(f)
        details.append({"id":a.get("id",str(i)),"parent":parent,"rename_count":renames[i],**f,
                        "fixed_frames":ax,"diverse_frames":ay})
    totals["parents"]=len(parents)
    totals["parent_all_rename_plans_invariant"]=sum(all(x["plan_invariant"] for x in p)
                                                    for p in parents.values())
    totals["parent_all_both_correct"]=sum(all(x["both_correct"] for x in p) for p in parents.values())
    return dict(results=dict(totals),totals=dict(totals),details=details,
                raw_fixed_digest=sha256("\0".join(tx).encode()).hexdigest(),
                raw_diverse_digest=sha256("\0".join(ty).encode()).hexdigest(),
                inference_allowed_fields=["text"],gold_access_stage="after_both_inference_passes")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--data-seed",type=int,default=31317)
    p.add_argument("--weights",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1,choices=[1,2,3,4]);p.add_argument("--parents",type=int,default=48)
    a=p.parse_args()
    if not 1<=a.parents<=128:raise ValueError("audit size outside bounds")
    import torch
    from train_neural_transfer_frames_renaming_v10 import load_model
    from vm_transfer_renaming_data import development_rows
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    model,cfg=load_model(a.weights)
    if cfg.get("seed")!=a.seed:raise ValueError("checkpoint seed differs")
    fixed=development_rows(a.data_seed,parents=a.parents,arm="fixed")
    diverse=development_rows(a.data_seed,parents=a.parents,arm="diverse")
    z=evaluate(model,fixed,diverse)
    z.update(seed=a.seed,training_arm=cfg["arm"],data_seed=a.data_seed,
             weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=a.out.parent,delete=False) as f:
        path=f.name;json.dump(z,f,indent=2);f.write("\n")
    os.replace(path,a.out)


if __name__=="__main__":
    main()

"""Score raw demonstration-conditioned answers without exposing offline grammar."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time


def public(row):
    def vec(x):
        if (not isinstance(x,(tuple,list)) or len(x)!=3 or
                any(type(v) is not int or not -2<=v<=2 for v in x)):
            raise ValueError("outside frozen latent-rule cube")
        return list(x)
    demos=row["demos"]
    if not isinstance(demos,(list,tuple)) or not 4<=len(demos)<=7:
        raise ValueError("expected four to seven raw demonstrations")
    out=[]
    for p in demos:
        if (not isinstance(p,(tuple,list)) or len(p)!=2 or type(p[1]) is not int or not -7<=p[1]<=7):
            raise ValueError("invalid raw behavior observation")
        out.append([vec(p[0]),p[1]])
    return dict(demos=out,query=vec(row["query"]))


class Retrieval:
    """Only previous training episodes, no grammar or complete projected function."""
    def __init__(self,rows):
        self.at_query=defaultdict(list);self.prior=defaultdict(Counter)
        for r in rows:
            src=public(r);q=tuple(src["query"])
            items=frozenset((tuple(x),v) for x,v in src["demos"])
            self.at_query[q].append((items,r["answer"]))
            self.prior[q][r["answer"]]+=1

    def run(self,row,prior_only=False):
        q=tuple(row["query"])
        if prior_only:
            counts=self.prior[q]
        else:
            pairs=frozenset((tuple(x),v) for x,v in row["demos"])
            nearest=None; counts=Counter()
            for d,y in self.at_query[q]:
                overlap=len(d&pairs)
                incompatible=sum(x==z and v!=w for x,v in pairs for z,w in d)
                # A contradiction disqualifies a neighbor as behavior evidence.
                if incompatible or overlap==0:continue
                sim=overlap/len(d|pairs)
                if nearest is None or sim>nearest:
                    nearest=sim;counts=Counter()
                if sim==nearest:counts[y]+=1
        z=counts.most_common(2)
        if not z or (len(z)==2 and z[0][1]==z[1][1]):
            return None
        return z[0][0]


def split_fields(a):
    from vm_hidden_rule_induction_data import training_rows,development_rows
    if a.fixture is None:
        raw=development_rows(1200+a.seed,parents=a.parents)
        digest=sha256(json.dumps(raw,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    else:
        x=a.fixture.read_bytes();digest=sha256(x).hexdigest()
        if digest!=a.fixture_sha:raise ValueError("independent demonstration panel digest differs")
        obj=json.loads(x);raw=obj["rows"] if isinstance(obj,dict) else obj
        if len(raw)!=a.expected_rows:raise ValueError("sealed demonstration inventory differs")
    evaluator=Retrieval(training_rows(a.seed,parents=a.fit_parents)) if a.mode in ("prior","nearest") else None
    return raw,digest,evaluator


def run(a):
    from vm_hidden_rule_induction_data import version_outputs
    c=process_time();w=perf_counter()
    raw,digest,lookup=split_fields(a)
    model=None;meta=None;weight_sha=None;score=None
    if a.weights is not None:
        import torch
        from train_neural_hidden_rule import load_model,score_row
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        model,meta=load_model(a.weights)
        if meta["seed"]!=a.seed:raise ValueError("different trained model seed")
        weight_sha=sha256(a.weights.read_bytes()).hexdigest()
        score=score_row
    ids=set();allrows=[]
    for row in raw:
        if row["id"] in ids or not isinstance(row["parent"],str):
            raise ValueError("invalid or duplicate hidden-rule identity")
        ids.add(row["id"])
        q=public(row)
        o=tuple(version_outputs(q["demos"],q["query"]))
        status="contradictory" if len(o)==0 else "ambiguous" if len(o)>1 else "unique"
        value=o[0] if len(o)==1 else None
        if (status,value)!=(row["status"],row["answer"]):
            raise ValueError(f"sealed answer differs from complete version space: {row['id']}")
        allrows.append((row,q,value,status))
    totals=defaultdict(Counter);parents=defaultdict(list);details=[]
    group_targets=defaultdict(list)
    for row,q,y,status in allrows:
        group_targets[row["parent"]].append((row["id"],y))
    evidence=defaultdict(list)
    for row,q,value,status in allrows:
        margin=None
        if score is not None:
            t=score(model,q);pred=t["prediction"]
            sib=group_targets[row["parent"]]
            if len(sib)==2 and value is not None:
                other=next((y for k,y in sib if k!=row["id"]),None)
                if other is not None and value!=other:
                    margin=float(t["scores"][value+7])-float(t["scores"][other+7])
                    evidence[row["parent"]].append(margin)
        elif lookup is not None:
            pred=lookup.run(q,prior_only=a.mode=="prior")
        else:pred=None
        if pred is not None and (type(pred) is not int or not -7<=pred<=7):
            raise ValueError("invalid bounded latent output")
        hit=pred==value
        for s in ("total",status):
            totals[s].update(rows=1,exact=hit,exact_positive=hit and value is not None,
                             accepted=pred is not None,false_accept=value is None and pred is not None,
                             refused=pred is None,wrong_value=value is not None and pred is not None and pred!=value)
        parents[row["parent"]].append((hit,value is not None))
        details.append(dict(id=row["id"],parent=row["parent"],status=status,target=value,prediction=pred,exact=hit,evidence_margin=margin))
    pairs={k:dict(rows=len(v),pair=len(v)==2 and all(h for h,_ in v),
                  supported_pair=len(v)==2 and all(t for _,t in v)) for k,v in parents.items()}
    timing=dict(cpu_seconds=process_time()-c)
    d=dict(mode=a.mode,seed=a.seed,results=totals,parents=pairs,
           complete_pairs=sum(v["pair"] for v in pairs.values()),
           complete_supported_pairs=sum(v["pair"] and v["supported_pair"] for v in pairs.values()),
           exclusive_evidence_pairs=sum(len(v)==2 and all(x>0 for x in v) for v in evidence.values()),
           eligible_evidence_pairs=sum(len(v)==2 for v in evidence.values()),
           details=details,config=meta,fixture_sha256=digest,weights_sha256=weight_sha,
           wall_seconds=perf_counter()-w,**timing)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    p=a.out.with_suffix(".tmp");p.write_text(json.dumps(d,allow_nan=False,indent=2)+"\n");p.replace(a.out)
    print(json.dumps({"mode":a.mode,"results":totals,"complete_pairs":d["complete_pairs"]}))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--expected-rows",type=int)
    p.add_argument("--parents",type=int,default=32)
    p.add_argument("--fit-parents",type=int,default=256)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--mode",required=True,choices=("model","nearest","prior","audit"))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if bool(a.weights)!=(a.mode=="model") or (a.fixture is not None and not (a.fixture_sha and a.expected_rows)):
        p.error("weights and seal parameters do not match mode")
    run(a)

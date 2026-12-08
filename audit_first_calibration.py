"""Fit on official TRAIN traces, then independently score first moves and answers."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import load_checkpoint,goal_pairs
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_gsm_baseline import read,separate
from learned_trace_planner import LIMIT
from neural_first_branch import CORE, encode_examples, pack
from neural_first_calibration import FirstCalibration,decode,labels,partial_action_loss
from train_constant_planner import batch,prepare


@torch.no_grad()
def raw(net,rows):
    all_o,all_p,all_g=[],[],[]
    for j in range(0,len(rows),48):
        part=rows[j:j+48]
        tok,pos,m,*_=batch(part,np.arange(len(part)))
        o,u,v,p=net(tok,pos,m,1,with_cube=True)
        all_o.append(o[:,0])
        all_p.append(p[:,0,:,:CORE,:CORE].flatten(-2))
        all_g.append(o[:,0].argmax(-1)*CORE**2+u[:,0].argmax(-1)*CORE+v[:,0].argmax(-1))
    return tuple(map(torch.cat,(all_o,all_p,all_g)))


def train(c,oo,pp,y,seed):
    opt=torch.optim.AdamW(c.parameters(),lr=.025,weight_decay=.015)
    rng=np.random.default_rng(seed)
    history=[]
    for j in range(300):
        ids=rng.integers(0,len(oo),48)
        loss=partial_action_loss(c(oo[ids],pp[ids]),y[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j%50==49:
            history.append(float(loss.detach()))
    return history


@torch.no_grad()
def first_metrics(c,o,p,g,y):
    z=c(o,p)
    n=len(z)
    ids=torch.arange(n)
    # STOP originally selected means no first arithmetic action.
    keep=g<4*CORE**2
    safe=g.clamp(max=y.shape[1]-1)
    gt=y[ids,safe]&keep
    choice=z.argmax(-1)
    q=y[ids,choice]
    return dict(cases=n,greedy=int(gt.sum()),calibrated=int(q.sum()),gained=int((q&~gt).sum()),
                lost=int((gt&~q).sum()))


@torch.no_grad()
def final_eval(net,c,rows,vocab,constants,core,division,*,pair=False):
    prep,rejected=encode_examples(rows,vocab)
    solved=[set(),set()]
    stop=[0,0]
    cache={}
    replacements=0
    for j in range(0,len(prep),48):
        x=prep[j:j+48]
        data=[k[1] for k in x]
        tok,p,m,*_=batch(data,np.arange(len(data)))
        o,a,b,scores=net(tok,p,m,LIMIT,with_cube=True)
        orig=pack(o,a,b)
        picked=c(o[:,0],scores[:,0,:,:CORE,:CORE].flatten(-2)).argmax(-1)
        selected=decode(picked)
        cplan=pack(*net(tok,p,m,LIMIT,first_action=selected))
        for k,h in enumerate(selected.tolist()):
            cplan[k][0]=tuple(h)
            replacements+=int(tuple(h)!=orig[k][0])
        const=[k[2] for k in x]
        for tag,prog in enumerate((orig,cplan)):
            out=replay_all(prog,const,constants,CORE,core,division,cache=cache)
            stop[tag]+=sum(g=="finished" for g,_ in out)
            for z,(status,ans) in zip(x,out,strict=True):
                try:
                    gold=Fraction(separate(rows[z[0]]["answer"])[1])
                except (ValueError,ZeroDivisionError):continue
                if status=="finished" and ans==gold:
                    solved[tag].add(z[0])
    a,b=solved
    return dict(rows=len(rows),excluded=len(rejected),greedy=len(a),calibrated=len(b),
                gained=len(b-a),lost=len(a-b),completed=stop,changed_first_actions=replacements,
                both_pairs=[sum(i in w and i+1 in w for i in range(0,len(rows),2)) for w in solved] if pair else None)


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    begin,cpu=time.perf_counter(),time.process_time()
    net,vocab,cfg=load_checkpoint(a.weights)
    if cfg["triplets"]!="reconciled" or cfg.get("support_route"):
        raise ValueError("calibrate only the original public checkpoints")
    voc,const,by_mode,ids=prepare(a.gsm,include_source_ids=True)
    if vocab!=voc or [str(x) for x in const]!=cfg["constants"]:
        raise ValueError("vocabulary or constants differ")
    data=by_mode["enhanced"]
    all_ids=ids["enhanced"]
    rng=np.random.default_rng(71567)
    draws=rng.permutation(len(data["train"]))[:2500].tolist()
    chosen=[data["train"][i] for i in draws]
    raw_o,raw_p,raw_g=raw(net,chosen)
    tr_y=labels(chosen)
    model=FirstCalibration()
    history=train(model,raw_o,raw_p,tr_y,71568)
    tstats=first_metrics(model,raw_o,raw_p,raw_g,tr_y)
    del raw_o,raw_p,raw_g,tr_y
    held=data["held"]
    h_o,h_p,h_g=raw(net,held)
    hstats=first_metrics(model,h_o,h_p,h_g,labels(held))
    print("first-action held",hstats,file=sys.stderr,flush=True)
    del h_o,h_p,h_g
    analysis={}
    # The test set is not used to pick or fit the head.
    if hstats["calibrated"]>=hstats["greedy"]:
        core=arithmetic(a.arithmetic)
        division=Ranker()
        with np.load(a.division,allow_pickle=False) as z:
            x=json.loads(str(z["metadata"]))
            if x["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
                raise ValueError("arithmetic mismatch")
            division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
        svamp=[dict(question=r["Body"]+" "+r["Question"],answer=f'#### {r["Answer"]}') for r in source(a.svamp)]
        asdiv,_=verified_rows(a.asdiv,a.gsm)
        for key,p in (("gsm",read(a.gsm,"test")),("svamp",svamp),("asdiv",asdiv),("goals",goal_pairs())):
            print("frozen",key,file=sys.stderr,flush=True)
            analysis[key]=final_eval(net,model,p,vocab,const,core,division,pair=key=="goals")
    else:
        analysis["stop"]="held first action quality declined; skipped formal rollout"
    cfg=dict(seed=cfg["seed"],base_sha256=sha256(a.weights.read_bytes()).hexdigest(),steps=300,
             selected_train_ids_sha256=sha256(json.dumps([all_ids["train"][i] for i in draws],
                                              separators=(",",":")).encode()).hexdigest(),
             held_ids_sha256=sha256(json.dumps(all_ids["held"],separators=(",",":")).encode()).hexdigest())
    np.savez_compressed(a.out,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                        **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    return dict(config=cfg,training_loss=history,train=tstats,held_first_action=hstats,external=analysis,
                weight_sha256=sha256(a.out.read_bytes()).hexdigest(),elapsed_seconds=time.perf_counter()-begin,
                cpu_seconds=time.process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--svamp",type=Path,required=True)
    p.add_argument("--asdiv",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2,choices=(1,2,3))
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("weights",type=Path)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    print(json.dumps(run(a),indent=2))

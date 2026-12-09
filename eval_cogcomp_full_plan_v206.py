"""Score V79 on prespecified new depth-two CogComp groups if domain gate passes."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_final_action_clause_v58 import numbers
from audit_grounded_dag_v79 import connected,execute_neural,exact_reference,plan,tree
from audit_svamp_two_step_scope_v50 import SERIAL_ZERO
from experiment_queue import atomic,read
from screen_cogcomp_full_plan_v205 import inspect

def scope(a):
    receipt,raw=inspect(a.source,{n:getattr(a,n) for n in ("gsm_train","gsm_test","asdiv","svamp")},include_rows=True)
    assert receipt["admitted"] and receipt["seal"]=="9871dd7f57bd831fb7959d97c35cd8b6c543698add1a64083e6fabfcfa40f03f"
    stats=Counter();families=Counter();held=[]
    for oid,p,ns,pos,ops,left,target in raw:
        prompt=SERIAL_ZERO.sub(r"\1",p)
        if any(n!=int(n) or not 0<n<=127 for n in ns):
            stats["outside_visible_domain"]+=1;continue
        nums=list(map(int,ns))
        if numbers(prompt)!=nums:
            stats["tokenization_changed_physical_indices"]+=1;continue
        i,j,k=pos if left else (pos[1],pos[2],pos[0])
        def node(op,l,r):return dict(op=op,left=l,right=r)
        rows=[node(ops[0],["raw",i],["raw",j]),
              node(ops[1],*( (["step",0],["raw",k]) if left else (["raw",k],["step",0]) ))]
        gold=plan(rows,len(nums));assert connected(gold)
        try:trace=exact_reference(gold,nums)
        except ValueError:
            stats["outside_intermediate_or_final_domain"]+=1;continue
        assert trace[-1]==target
        families[ops]+=1;held.append((oid,prompt,nums,gold,trace,ops))
    seal=sha256(repr(held).encode()).hexdigest()
    return held,dict(admitted=len(held)>=30 and sum(n>=5 for n in families.values())>=3,
                     groups=len(held),families=families,counts=stats,seal=seal)
def main(a):
    held,s=scope(a)
    if not a.arm:
        atomic(a.out,s);return
    prev=read(a.scope)
    assert s==prev and s["admitted"]
    import torch
    from train_neural_grounded_dag_v79 import load_model,score_row
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    wo=a.root/f"grounded-dag-v79-fit-{a.arm}-{a.seed}"/"weights.npz"
    wh=sha256(wo.read_bytes()).hexdigest()
    assert wh==read(a.root/"autonomy-v111"/f"v176-gsmplus-{a.arm}-{a.seed}.json")["weight_sha"]
    model,cfg=load_model(wo)
    assert (cfg["arm"],cfg["seed"])==(a.arm,a.seed)
    net=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    result=defaultdict(Counter)
    with torch.inference_mode():
        predictions=[score_row(model,dict(prompt=p)) for _,p,_,_,_,_ in held]
        for pred,(_,_,nums,gold,trace,ops) in zip(predictions,held,strict=True):
            guess=plan(pred.get("path",pred.get("program")) if isinstance(pred,dict) else pred,len(nums))
            v,_,_=execute_neural(guess,nums,net);oracle,_,_=execute_neural(gold,nums,net)
            found_tree=tree(guess);expected_tree=tree(gold)
            row=dict(rows=1,valid=int(guess is not None),connected=int(guess is not None and connected(guess)),
                     first_action=int(guess is not None and guess[0]==gold[0]),exact_tree=int(found_tree==expected_tree),
                     exact_two_ordered_actions=int(guess==gold),end_to_end_answer=int(v==trace[-1]),oracle= int(oracle==trace[-1]))
            for k in ("all",ops):result[k].update(row)
    atomic(a.out,dict(arm=a.arm,seed=a.seed,scope=s["seal"],metrics=result,weight_sha=wh,executor_sha=DIGIT_SHA))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("source","gsm-train","gsm-test","asdiv","svamp","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--scope",type=Path);p.add_argument("--root",type=Path)
    p.add_argument("--arm",choices=("neutral","conditioned"));p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--threads",type=int,choices=(1,),required=True);main(p.parse_args())

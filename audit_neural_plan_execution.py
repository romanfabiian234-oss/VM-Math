"""Score a predicted program, and independently try it on the frozen neural calculator."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import hashlib
import json
from operator import add,sub,mul,truediv
from pathlib import Path
import time

import numpy as np
import torch

from learned_arithmetic_chain import P,VOCAB
from learned_digit_chain import DigitNet
from learned_trace_planner import MENTIONS,LIMIT,Planner,batch,split
from train_factor_planner import Packed,Factor


def load(path,k,vocab):
    with np.load(path,allow_pickle=False) as z:
        if vocab!=z["vocab"].tolist():
            raise ValueError("model/tokenizer mismatch")
        net={"legacy":Planner,"packed":Packed,"factor":Factor}[k](len(vocab))
        net.load_state_dict({name:torch.from_numpy(z[name].copy()) for name in z.files
                             if name not in ("vocab","metadata")})
    net.eval()
    return net


def arithmetic(path):
    with np.load(path,allow_pickle=False) as z:
        config=json.loads(str(z["metadata"]))
        net=DigitNet(config["width"],config["lexical"])
        net.load_state_dict({name:torch.from_numpy(z[name].copy()) for name in z.files if name!="metadata"})
    net.eval()
    return net


NEURAL_OPERATION=(0,1,3)  # Planner multiplication is digit-model class 3.


def calc(neural,op,x,y,divider=None,wide=False):
    # A neural domain guard: no exact evaluator supplies any value to
    # the network. Outside the published unsigned modular domain we refuse.
    if x.denominator!=1 or y.denominator!=1 or not(0<=x<10**8 and 0<=y<10**8):
        return None
    i,j=int(x),int(y)
    if op==3:
        if divider is None or not 1<=j<=(100 if wide else 99):
            return None
        from learned_division_selector import run_digits
        d=torch.tensor([list(map(int,str(j).zfill(2)))])
        n=torch.tensor([list(map(int,str(i).zfill(8)))])
        q,r,valid=run_digits(divider,neural,n,d)
        if not bool(valid[0]) or bool((r[0]!=0).any()):
            return None
        return Q(int("".join(map(str,q[0].tolist()))))
    if op==2:
        if j>=10 and i<10:
            i,j=j,i
        if j>=10:
            if not wide:
                return None
            from learned_neural_product import product,digits as word_digits
            l=torch.tensor([word_digits(i,8)])
            r=torch.tensor([word_digits(j,8)])
            z,valid=product(neural,l,r)
            if not bool(valid[0]):
                return None
            return Q(int("".join(str(int(x)) for x in reversed(z[0]))))
    def digits(v):
        return list(map(int,str(v).zfill(8)[::-1]))
    left=torch.tensor([digits(i)])
    right=torch.tensor([[digits(j)]])
    words=[1 if w=="@" else VOCAB[w] for w in P[NEURAL_OPERATION[op]][0]]
    t=torch.tensor([[words+[0]*(6-len(words))]])
    digit,carry,_=neural(left,right,t)
    carry_digit=int(carry[0,0,-1].argmax())
    if carry_digit!=1:
        return None
    return Q(int("".join(str(int(a)) for a in reversed(digit[0,0].argmax(-1)))))


def replay(program,evidence,mode,model,divider=None,wide=False):
    mem={i:v for i,v in enumerate(evidence)}
    answer=None
    for j,(op,a,b) in enumerate(program):
        if op==4:
            return "finished" if answer is not None else "empty",answer
        u,v=mem.get(a),mem.get(b)
        if u is None or v is None:
            return "unavailable_pointer",None
        try:
            answer=(add,sub,mul,truediv)[op](u,v) if mode=="offline_verify" else calc(model,op,u,v,divider,wide)
        except ZeroDivisionError:
            return "unsupported_arithmetic",None
        if answer is None or max(answer.numerator.bit_length(),answer.denominator.bit_length())>192:
            return "unsupported_arithmetic",None
        mem[MENTIONS+j]=answer
    return "did_not_stop",None


@torch.no_grad()
def run(a):
    torch.set_num_threads(2)
    begin=time.perf_counter()
    vocab,row,_,records=split(a.data,include_records=True)
    p=load(a.weights,a.architecture,vocab)
    f=arithmetic(a.arithmetic)
    rows=row["structural_holdout"]
    checks=records["structural_holdout"]
    totals={m:Counter() for m in ("offline_verify","neural_chain")}
    selected=None
    if getattr(a,"division",None) is not None:
        from learned_division_selector import Ranker
        with np.load(a.division,allow_pickle=False) as saved:
            contract=json.loads(str(saved["metadata"]))
            if contract["base_sha256"]!=hashlib.sha256(a.arithmetic.read_bytes()).hexdigest():
                raise ValueError("division checkpoint expects different arithmetic weights")
            selected=Ranker()
            selected.load_state_dict({"score.weight":torch.from_numpy(saved["score.weight"].copy())})
        totals["with_learned_division"]=Counter()
        if getattr(a,"extend",False):
            totals["with_extended_neural_arithmetic"]=Counter()
    disagree=0
    for i in range(0,len(rows),32):
        tok,index,visible,*_=batch(rows[i:i+32],np.arange(min(len(rows)-i,32)))
        candidates=[x.argmax(-1).tolist() for x in p(tok,index,visible,LIMIT)]
        for j,items in enumerate(zip(*candidates,strict=True)):
            program=list(zip(*items,strict=True))
            vs,gold=checks[i+j]
            answer={}
            for mode in totals:
                tag,v=replay(program,vs,mode,f,selected if mode.startswith("with_") else None,
                             mode=="with_extended_neural_arithmetic")
                totals[mode][tag]+=1
                totals[mode]["correct"]+=int(tag=="finished" and v==gold)
                answer[mode]=(tag,v)
            if all(answer[k][0]=="finished" for k in ("offline_verify","neural_chain")):
                disagree+=answer["offline_verify"][1]!=answer["neural_chain"][1]
    return dict(n=len(rows),frozen_planner=a.architecture,disagree_both_finished=disagree,
                models=totals,weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                wall_seconds=time.perf_counter()-begin)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("--architecture",choices=("legacy","packed","factor"),default="legacy")
    p.add_argument("--division",type=Path)
    p.add_argument("--extend",action="store_true")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    args=p.parse_args()
    print(json.dumps(run(args),indent=2))

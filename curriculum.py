"""Test whether tree curriculum improves unseen pairs without teaching hidden pairs.

A commutative pair and its reversed order are in the same split. Both arms see
the same single-node examples in the same order. The arm with short trees also
gets a second differentiable loss through 512 short trees constructed only
from allowed pairs; the matched control gets a second loss on three extra
single nodes instead. Test trees never supply intermediate labels.
"""
import argparse
import json
from pathlib import Path
import resource
import time

import torch
from torch.nn import functional as F

from modular import Engine, eval_tree, residue


def split(mod):
    op,a,b=torch.cartesian_prod(torch.arange(3),torch.arange(mod),torch.arange(mod)).T
    lo=torch.where(op==1,a,torch.minimum(a,b))
    hi=torch.where(op==1,b,torch.maximum(a,b))
    # Split cap on canonical tasks, not row order. Model seeds do not affect it.
    z=((op*97+lo*73+hi*41+lo*hi*157)**3)%1009
    return op,a,b,(z%5!=0)


def short_trees(mod,ok,g):
    leaves=[]; lows=[]; tops=[]; targets=[]; considered=0
    while sum(x.numel() for x in targets)<512:
        considered+=1
        if considered>32: raise RuntimeError("not enough legal compositions")
        d=torch.randint(mod,(1024,4),generator=g)
        low=torch.randint(3,(1024,2),generator=g)
        high=torch.randint(3,(1024,1),generator=g)
        j=residue(low,d[:,::2],d[:,1::2],mod)
        valid=ok[low,d[:,::2],d[:,1::2]].all(1)&ok[high[:,0],j[:,0],j[:,1]]
        leaves.append(d[valid]); lows.append(low[valid]); tops.append(high[valid])
        targets.append(residue(high[:,0],j[:,0],j[:,1],mod)[valid])
    return tuple(torch.cat(t)[:512] for t in (leaves,lows,tops,targets))


def train(args, mode, seed):
    p=args.mod
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(1220+seed)
    g_extra=torch.Generator().manual_seed(2220+seed)
    m=Engine(p)
    op,a,b,known=split(p)
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.005)
    i0=torch.where(known)[0]
    xd,ops,tops,yd=short_trees(p,known.reshape(3,p,p),g_extra)
    xd=F.one_hot(xd,p).float()
    labels=residue(op,a,b,p)
    x1,x2=F.one_hot(a,p).float(),F.one_hot(b,p).float()
    start=time.perf_counter(); cpu0=time.process_time()
    for _ in range(args.steps):
        j=i0[torch.randint(len(i0),(96,),generator=g)]
        loss=F.cross_entropy(m(x1[j],x2[j],op[j]),labels[j])
        if mode=="tree":
            z=torch.randint(len(yd),(32,),generator=g_extra)
            h=m(xd[z,::2],xd[z,1::2],ops[z]).softmax(-1)
            extra=m(h[:,::2],h[:,1::2],tops[z])[:,0]
            aux=F.cross_entropy(extra,yd[z])
        else:
            k=i0[torch.randint(len(i0),(96,),generator=g_extra)]
            aux=F.cross_entropy(m(x1[k],x2[k],op[k]),labels[k])
        opt.zero_grad(set_to_none=True)
        (loss+.5*aux).backward();opt.step()
    train_s=time.perf_counter()-start; cpu_s=time.process_time()-cpu0
    with torch.no_grad():
        correct=m(x1,x2,op).argmax(-1)==labels
    return {"mode":mode,"seed":seed,"known":int(known.sum()),"known_correct":int((known&correct).sum()),
            "hidden":int((~known).sum()),"hidden_correct":int((~known&correct).sum()),
            "training_s":train_s,"cpu_s":cpu_s,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            "tree_test":[eval_tree(m,k,18343+k,500,d) for k in (2,3,4) for d in (False,True)]}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mod",type=int,choices=(17,31),default=17)
    cli.add_argument("--steps",type=int,default=1400)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    if not 1<=args.steps<=3000: cli.error("steps must be <= 3000")
    torch.set_num_threads(1)
    out={"modulus":args.mod,"steps":args.steps,"rows":[]}
    for seed in (7,23,47):
        for mode in ("single","tree"):
            row=train(args,mode,seed)
            out["rows"].append(row)
            print(mode,seed,row["hidden_correct"],row["hidden"],
                  [(x["depth"],x["mode"],x["correct"]) for x in row["tree_test"]],flush=True)
            args.out.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__": main()

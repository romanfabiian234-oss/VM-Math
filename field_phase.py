"""Learn dual circular coordinates for opaque prime-field symbols.

Only addition and multiplication labels are observed. Inverse operations
are evaluated zero-shot using conjugation. Arithmetic is oracle-only.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from group_phase import Dense, Phase
from train import atomic_npz


def panel(p, seed):
    rng = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(p, generator=rng)
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    ids = torch.argsort(permutation)
    x, y = ids[a], ids[b]
    inv = torch.tensor([0]+[pow(i, -1, p) for i in range(1, p)])
    table = permutation[torch.stack(((x+y)%p, x*y%p, (x-y)%p, (x*inv[y])%p))]
    table[3, :, y[0] == 0] = p
    random = torch.rand(p, p, generator=rng)
    score = random[a.minimum(b), a.maximum(b)]
    split = torch.where(score < .24, 2, torch.where(score < .38, 1, 0))
    return table, split


def learn_zero(table, train):
    valid = []
    for row in range(len(train)):
        targets = table[1, row, train[row]]
        if len(targets) >= 3 and bool((targets == row).all()):
            valid.append(row)
    if len(valid) != 1:
        raise ValueError("No unique absorbing symbol in training examples")
    return valid[0]


class Field(nn.Module):
    def __init__(self, p, zero):
        super().__init__()
        self.add = Phase(p, 1)
        self.mul = Phase(p-1, 1)
        self.register_buffer("zero", torch.tensor(zero))
        self.register_buffer("nonzero", torch.arange(p)[torch.arange(p) != zero])

    def phase_logits(self, a, b, which, inverse=False):
        if which == 1:
            a, b = a-(a>self.zero).long(), b-(b>self.zero).long()
            a, b = a.clamp(0, len(self.nonzero)-1), b.clamp(0, len(self.nonzero)-1)
        model = self.add if which == 0 else self.mul
        return model(a, b, torch.full_like(a, inverse, dtype=torch.bool))

    def infer(self, a, b, op):
        p = len(self.nonzero)+1
        a, b = a.clamp(0, p-1), b.clamp(0, p-1)
        z = self.phase_logits(a, b, op%2, op>=2).argmax(-1)
        if op%2:
            z = torch.where((a == self.zero)|(b == self.zero), self.zero, self.nonzero[z])
        if op == 3:
            z = torch.where(b == self.zero, p, z)
        return z


def fitting_data(p, table, split, zero, kind):
    result = []
    for op in (0, 1):
        mask = split == 0
        if kind == "dual" and op == 1:
            mask = mask.clone()
            mask[zero] = mask[:, zero] = False
        a, b = mask.nonzero().T
        targets = table[op,a,b]
        if kind == "dual" and op == 1:
            targets = targets-(targets>zero).long()
        result.append((a,b,targets))
    return result


def fit(p, zero, kind, data, seed, steps):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+633)
    model = Field(p, zero) if kind == "dual" else Dense(p, 8)
    opt = torch.optim.Adam(model.parameters(), lr=.035 if kind == "dual" else .006)
    for _ in range(steps):
        loss = 0
        for op, (a,b,y) in enumerate(data):
            i = torch.randint(len(y), (128,), generator=rng)
            v = model.phase_logits(a[i], b[i], op) if kind == "dual" else model(a[i], b[i], torch.full_like(i, bool(op),dtype=torch.bool))
            loss = loss+F.cross_entropy(v, y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def atomic(model, table, split, subset, op):
    a,b = (split == subset).nonzero().T
    pred = model.infer(a,b,op) if isinstance(model, Field) else model(a,b,torch.full_like(a,bool(op),dtype=torch.bool)).argmax(-1)
    gold = table[op,a,b]
    return [int((pred == gold).sum()), len(gold)]


def levels(rng, size, depth, mode):
    if mode == "mixed":
        return [torch.randint(2,(size,2**width),generator=rng) for width in range(depth-1,-1,-1)]
    if mode == "inverse":
        return [torch.randint(4,(size,2**width),generator=rng) for width in range(depth-1,-1,-1)]
    if mode == "alternating":
        return [torch.full((size,2**width),width%2) for width in range(depth-1,-1,-1)]
    raise ValueError(mode)


@torch.no_grad()
def tree(model, table, split, depth, mode, seed, size=512):
    p=len(split)
    rng=torch.Generator().manual_seed(seed)
    # Every first-layer sibling pair is held out in every operation/direction.
    a,b = (split == 2).nonzero().T
    index=torch.randint(len(a),(size,2**(depth-1)),generator=rng)
    gold = torch.stack((a[index],b[index]),-1).flatten(1)
    pred=gold.clone()
    for ops in levels(rng,size,depth,mode):
        next_gold = table[ops,gold[:,::2].clamp_max(p-1),gold[:,1::2].clamp_max(p-1)]
        next_gold[(gold[:,::2]==p)|(gold[:,1::2]==p)]=p
        gold=next_gold
        pa,pb=pred[:,::2],pred[:,1::2]
        if isinstance(model,Field):
            pred=torch.full_like(pa,p)
            for o in range(4):
                mask=(ops==o)&(pa<p)&(pb<p)
                pred[mask]=model.infer(pa[mask],pb[mask],o)
        else:
            pred=model(pa,pb,ops.bool()).argmax(-1)
    gold,pred=gold[:,0],pred[:,0]
    valid = gold != p
    return {"valid_correct":int(((gold==pred)&valid).sum()),"valid_n":int(valid.sum()),
            "invalid_refused":int(((pred==p)&~valid).sum()),"invalid_n":int((~valid).sum()),
            "false_refusals":int(((pred==p)&valid).sum())}


def save(model, path, p, seed, problem, steps):
    atomic_npz(path, {"meta":json.dumps({"schema":1,"p":p,"seed":seed,"problem":problem,"steps":steps}),
                      **{key:v.detach().numpy() for key,v in model.state_dict().items()}})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--p",type=int,required=True,choices=(17,31,61))
    cli.add_argument("--problem",type=int,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--weights",type=Path,required=True)
    args=cli.parse_args()
    torch.set_num_threads(1)
    p,problem=args.p,args.problem
    table,split=panel(p,problem)
    zero=learn_zero(table,split==0)
    rows=[]
    start=time.perf_counter()
    cpu=time.process_time()
    for seed in (71,133,419):
        for kind,repeats,steps in (("dense",1,1600),("dual",1,1600),("dual",4,400)):
            data=fitting_data(p,table,split,zero,kind)
            candidates=[]
            for i in range(repeats):
                s=seed+104729*i
                m=fit(p,zero,kind,data,s,steps)
                dev=sum(atomic(m,table,split,1,o)[0] for o in (0,1))
                path=args.weights/f"field-{p}-{problem}-{kind}-{seed}-{repeats}-{i}.npz"
                save(m,path,p,s,problem,steps)
                candidates.append((m,dev))
            selected=max(range(repeats),key=lambda i:candidates[i][1])
            m,_=candidates[selected]
            atomic_scores=[atomic(m,table,split,2,o) for o in range(4 if kind=="dual" else 2)]
            trees={f"{mode}-{depth}":tree(m,table,split,depth,mode,problem+1517+depth)
                   for mode in (("mixed","alternating","inverse") if kind=="dual" else ("mixed","alternating"))
                   for depth in (2,4,6)}
            rows.append({"seed":seed,"kind":kind,"restarts":repeats,"steps_each":steps,
                         "params":sum(v.numel() for v in m.parameters()),"chosen":selected,
                         "dev_counts":[v for _,v in candidates],"test_ops_add_mul_sub_div":atomic_scores,
                         "test_trees":trees})
            print(seed,kind,repeats,atomic_scores,trees.get("inverse-6"),flush=True)
            args.out.write_text(json.dumps({"p":p,"problem":problem,"zero_learned_id":zero,
                 "pairs_train_dev_test":torch.bincount(split.flatten(),minlength=3).tolist(),"trials":rows,
                 "train_eval_cpu_s":time.process_time()-cpu,"train_eval_wall_s":time.perf_counter()-start,
                 "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},indent=2)+"\n")


if __name__ == "__main__":
    main()

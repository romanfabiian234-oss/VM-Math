"""Offline diagnostic of whether a tiny first-action beam contains the reference."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from learned_gsm_baseline import Q, UNK, read, tokens
from learned_trace_planner import MENTIONS, WORDS, OPS
from neural_trace_corpus import Unresolved, annotation
from train_constant_planner import CORE, batch


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    test=read(a.data,"test")
    results=[]
    for w in a.weights:
        net,vocab,cfg=load_checkpoint(w)
        if cfg["triplets"]!="reconciled" or cfg.get("support_route"):
            raise ValueError("expected ungated reconciled model")
        slots={x:i for i,x in enumerate(vocab)}
        constants=tuple(Fraction(x) for x in cfg["constants"])
        prepared=[]
        rejected=Counter()
        for row in test:
            q=row["question"]
            try:
                spans,prog=annotation(q,row["answer"],word_numbers=True,constants=constants)
            except Unresolved as exc:
                rejected[str(exc)]+=1
                continue
            u=[Q,*[slots.get(word,UNK) for word in tokens(q)]]
            loc=[1+len(tokens(q[:s])) for s,_ in spans]
            if len(loc)>MENTIONS or len(u)>WORDS or max(loc)>=len(u):
                rejected["scope"]+=1
                continue
            first=prog[0]
            op=OPS[first.op]
            key=lambda i: i if i<len(loc) else MENTIONS+i-len(loc)
            good={(op,key(l),key(r)) for l in first.left_slots for r in first.right_slots}
            if op in (0,2):
                good|={(o,r,l) for o,l,r in good}
            prepared.append(((u,loc,[]),good))
        counts=Counter(cases=len(prepared))
        for i in range(0,len(prepared),32):
            part=prepared[i:i+32]
            tok,pos,mask,*_=batch([r[0] for r in part],np.arange(len(part)))
            op,_,_,cube=net(tok,pos,mask,1,with_cube=True)
            logits=op[:,0]
            pair=cube[:,0,:CORE,:CORE].reshape(len(part),4,-1)
            valid=pair>-9000
            vp=pair.masked_fill(~valid,-1e8)
            raw=(vp.log_softmax(-1)+logits.log_softmax(-1)[:,:4,None]).masked_fill(~valid,-1e8)
            raw=torch.cat((raw.flatten(1),logits.log_softmax(-1)[:,4:5]),-1)
            choices=raw.topk(4,dim=-1).indices.tolist()
            greedy_op=logits.argmax(-1).tolist()
            greedy_slot=pair.argmax(-1).tolist()
            for j,(_,gold) in enumerate(part):
                encode=lambda case:case[0]*CORE**2+case[1]*CORE+case[2]
                hits={encode(z) for z in gold}
                op=greedy_op[j]
                greedy=op*CORE**2+greedy_slot[j][op] if op<4 else 4*CORE**2
                counts.update(op_match=int(op in {t[0] for t in gold}),greedy=int(greedy in hits),
                              joint1=int(choices[j][0] in hits),joint2=int(bool(hits.intersection(choices[j][:2]))),
                              joint4=int(bool(hits.intersection(choices[j]))),
                              four_rescues_greedy=int(greedy not in hits and bool(hits.intersection(choices[j]))))
        results.append(dict(seed=cfg["seed"],weights_sha256=sha256(w.read_bytes()).hexdigest(),
                            counts=counts,excluded=rejected))
    return dict(test_sha256=sha256((a.data/"test.jsonl").read_bytes()).hexdigest(),results=results,
                caveat="gold labels used only offline; a first-action match is not a correct whole program or answer")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    print(json.dumps(run(p.parse_args()),indent=2))

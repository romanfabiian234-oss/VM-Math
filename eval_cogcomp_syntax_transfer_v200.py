"""Score frozen scratch syntax role checkpoints on exact-author CogComp singletons."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from audit_cogcomp_subtraction_v199 import NUMBER,check
from experiment_queue import atomic
from signed_syntax_v198 import MARKERS,scrub

def tokens(q):
    islot=iter(MARKERS)
    s=NUMBER.sub(lambda _:next(islot),q.lower())
    tv=tuple(re.findall("[a-z]+",s))
    assert all(tv.count(m)==1 for m in MARKERS)
    return tv

def evaluate(rows,root,checkpoint_prefix="v198-signed-syntax"):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    class Model(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.emb=nn.Embedding(n,24,padding_idx=0)
            self.rec=nn.GRU(24,24,batch_first=True,bidirectional=True)
            self.head=nn.Sequential(nn.Linear(48,24),nn.Tanh(),nn.Linear(24,1))
        def forward(self, ids, pos, length):
            packed=nn.utils.rnn.pack_padded_sequence(self.emb(ids),length,batch_first=True,enforce_sorted=False)
            h=nn.utils.rnn.pad_packed_sequence(self.rec(packed)[0],batch_first=True)[0]
            return self.head(h[torch.arange(len(ids))[:,None],pos]).squeeze(-1)
    res={}
    raw=[tokens(q) for _,q,_,_ in rows]
    totals=Counter(t for _,_,t,_ in rows)
    for seed in (37,83):
        for arm in ("native","scrubbed"):
            key=f"{arm}-{seed}"
            checkpoint=root/f"{checkpoint_prefix}-{key}.pt"
            expected=json.loads(checkpoint.with_suffix(".json").read_text())["weight_sha256"]
            assert sha256(checkpoint.read_bytes()).hexdigest()==expected
            weight=torch.load(checkpoint,weights_only=True,map_location="cpu")
            assert (weight["arm"],weight["seed"])==(arm,seed)
            vocab=weight["vocabulary"]
            seq=[scrub(x) for x in raw] if arm=="scrubbed" else raw
            model=Model(len(vocab)+2)
            model.load_state_dict(weight["model"],strict=True)
            model.eval()
            correct=Counter(); answers=0
            with torch.inference_mode():
                for i in range(0,len(rows),32):
                    sample=seq[i:i+32]; longest=max(map(len,sample))
                    ids=torch.tensor([[vocab.get(w,1) for w in x]+[0]*(longest-len(x)) for x in sample])
                    pos=torch.tensor([[x.index(m) for m in MARKERS] for x in sample])
                    length=torch.tensor(list(map(len,sample)))
                    preds=model(ids,pos,length).argmax(1).tolist()
                    for guess,(_,_,label,nums) in zip(preds,rows[i:i+32]):
                        correct[label]+=int(guess==label)
                        answers+=int(nums[guess]-nums[1-guess]==nums[label]-nums[1-label])
            assert sum(correct.values())==answers
            res[key]=dict(correct_by_direction={i:correct[i] for i in (0,1)},
                          exact_answer=answers,
                          balanced_accuracy=sum(correct[i]/totals[i] for i in (0,1))/2,
                          in_vocab_tokens=sum(w in vocab for x in raw for w in x),
                          tokens=sum(map(len,raw)),weight_sha256=expected)
    return res

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("source","gsm-train","gsm-test","svamp","asdiv","root","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--threads",required=True,type=int,choices=(1,))
    a=p.parse_args()
    source,rows=check(a.source,{k:getattr(a,k) for k in ("gsm_train","gsm_test","svamp","asdiv")},include_rows=True)
    rows=[row for row in rows if row[0] not in (1,2)]
    totals=Counter(t for _,_,t,_ in rows)
    assert not source["admitted"]
    ready=len(rows)>=100 and all(totals[i]>=25 for i in (0,1))
    result=evaluate(rows,a.root) if ready else {}
    supported=ready and all(result[f"native-{i}"]["balanced_accuracy"]>=.65 and
                           result[f"native-{i}"]["balanced_accuracy"]-result[f"scrubbed-{i}"]["balanced_accuracy"]>=.10 for i in (37,83))
    atomic(a.out,dict(scope_passed=ready,paired_scope_passed=False,supported=supported,measured=result,
                      totals=totals,seal=sha256(json.dumps(rows).encode()).hexdigest(),
                      excluded_viewed_ids=[1,2],known_first_position_balanced_accuracy=.5))

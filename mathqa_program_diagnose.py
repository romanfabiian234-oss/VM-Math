"""Dev-only diagnostics; compare greedy to correct-prefix next-token prediction."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from mathqa_program import Decoder, allowed, features, labels, pools, predict
from mathqa_verified import ARITIES, numbers


@torch.no_grad()
def run(archive, checkpoint):
    torch.set_num_threads(1)
    sets = pools(archive)
    train, dev = sets["train"], sets["dev"]
    train_gold, dev_gold = labels(train), labels(dev)
    x = torch.from_numpy((features(dev)/3).astype(np.float32))
    with np.load(checkpoint, allow_pickle=False) as f:
        vocab = tuple(f["vocab"].tolist())
        model = Decoder(len(vocab))
        model.load_state_dict({n: torch.from_numpy(f[n]) for n in model.state_dict()})
    model.eval()
    idx = {w:i for i,w in enumerate(vocab)}
    count = Counter()
    for i, seq in enumerate(dev_gold):
        if any(w not in idx for w in seq):
            count["outside_vocabulary"] += 1
            continue
        prev = torch.tensor([[1, *map(idx.__getitem__, seq)]])
        logits, _ = model(x[i:i+1], prev)
        left = step = 0
        n = len(numbers(dev[i].question))
        for j,w in enumerate([*seq, "<end>"]):
            valid = allowed(vocab, n, step, left)
            chosen = vocab[valid[int(logits[0,j,valid].argmax())]]
            kind = ("first_op" if j==0 else "later_op") if w in ARITIES else (
                "source_pointer" if w[0]=="n" else "register" if w[0]=="#" else
                "constant" if w[0]=="c" else "end")
            count[kind+"_total"] += 1
            count[kind+"_right"] += int(chosen==w)
            if left:
                left-=1
                step+=int(left==0)
            elif w in ARITIES:
                left=ARITIES[w]
    greedy = predict(model, x, dev, vocab)
    return {"dev_teacher_forced": dict(sorted(count.items())),
            "dev_gold_first_op": Counter(q[0] for q in dev_gold),
            "train_gold_first_op": Counter(q[0] for q in train_gold),
            "dev_greedy_first_op": Counter(p.split("(",1)[0] if p else "none" for p in greedy),
            "dev_gold_steps": Counter(sum(w in ARITIES for w in q) for q in dev_gold),
            "dev_greedy_steps": Counter(p.count("(") if p else 0 for p in greedy)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.archive,a.checkpoint),indent=2)+"\n")

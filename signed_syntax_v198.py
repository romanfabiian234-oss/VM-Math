"""Matched sequence-role diagnostic using author-written synthetic prompts only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import time
from experiment_queue import atomic

FIT = (
    "subtract {sub} from {base}",
    "take {sub} away from {base}",
    "reduce {base} by {sub}",
    "decrease {base} by {sub}",
    "start with {base} and subtract {sub}",
    "from {base} please subtract {sub}",
    "begin with {base} and take away {sub}",
    "what remains after taking {sub} away from {base}",
    "what is left when you reduce {base} by {sub}",
    "deduct {sub} from {base}",
    "given {base} deduct {sub}",
    "take away {sub} starting with {base}",
)
HELD = {
    "shared_cues": (
        "please reduce by {sub} the value tagged {base}",
        "subtract from {base} the entry tagged {sub}",
        "take {sub} away leaving the result based on {base}",
        "from the value {base} take {sub} away",
        "the entry to decrease is {base} decrease it by {sub}",
        "deduct from {base} the amount identified as {sub}",
        "what do you get when you subtract {sub} from the value recorded at {base}",
        "what remains when you start with {base} then deduct {sub}",
    ),
    "novel_cues": (
        "the minuend is {base} and the subtrahend is {sub}",
        "use {sub} as the subtrahend and {base} as the minuend",
        "work out {base} minus {sub}",
        "remove {sub} from the initial quantity {base}",
        "the amount removed is {sub} and the initial quantity is {base}",
        "write the signed difference with {base} on the left and {sub} on the right",
    ),
}
WRAPPERS = {
    "fit": (("", ""), ("using the two entries", "show the result"), ("for this table", "")),
    "shared_cues": (("answer the following", ""), ("", "record your answer")),
    "novel_cues": (("answer the following", ""), ("", "record your answer")),
}
MARKERS = ("cellalpha", "cellbeta")

def corpus():
    result = {}
    for bucket, forms in {"fit": FIT, **HELD}.items():
        off = {"fit": 10, "shared_cues": 1000, "novel_cues": 3000}[bucket]
        pairs = []
        for t, form in enumerate(forms):
            for j, (prefix, suffix) in enumerate(WRAPPERS[bucket]):
                for k in range(2):
                    lo = off + (t * 3 + j) * 10 + k
                    hi = lo + 5
                    values = (lo, hi) if (k + t + j) % 2 else (hi, lo)
                    pair = []
                    for role in (0, 1):
                        phrase = " ".join((prefix, form.format(base=MARKERS[role], sub=MARKERS[1-role]), suffix))
                        tokens = tuple(re.findall("[a-z]+", phrase))
                        assert all(tokens.count(marker) == 1 for marker in MARKERS)
                        label = values[role] - values[1-role]
                        pair.append((tokens, role, values, label))
                    assert pair[0][-1] == -pair[1][-1] != 0
                    pairs.append(pair)
        result[bucket] = pairs
    return result

def scrub(tokens):
    ordinary = iter(sorted(tok for tok in tokens if tok not in MARKERS))
    return tuple(tok if tok in MARKERS else next(ordinary) for tok in tokens)

def audit(data):
    shapes = [{tuple("*" if t in MARKERS else t for t in x[0]) for group in pairs for x in group}
              for pairs in data.values()]
    nums = [{v for group in pairs for x in group for v in x[2]} for pairs in data.values()]
    assert all(not (a & b) for i,a in enumerate(shapes) for b in shapes[i+1:])
    assert all(not (a & b) for i,a in enumerate(nums) for b in nums[i+1:])
    assert all([x[1] for x in pair] == [0, 1] for pairs in data.values() for pair in pairs)
    return {k: {"pairs": len(p), "unique_frames": len(s), "seal": sha256(json.dumps(p).encode()).hexdigest()}
            for (k,p),s in zip(data.items(),shapes)}

def train(seed, arm, data):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    vocab = {word: i+2 for i,word in enumerate(sorted({tok for pair in data["fit"] for x in pair for tok in x[0]}))}
    # Unknown held words remain distinct from padding, never enter the fit vocabulary.
    def batch(groups):
        rows = [x for pair in groups for x in pair]
        toks = [scrub(x[0]) if arm == "scrubbed" else x[0] for x in rows]
        n = max(map(len,toks))
        ids = torch.tensor([[vocab.get(w,1) for w in s]+[0]*(n-len(s)) for s in toks])
        pos = torch.tensor([[s.index(m) for m in MARKERS] for s in toks])
        length = torch.tensor(list(map(len,toks)))
        return ids,pos,length,torch.tensor([x[1] for x in rows]),rows
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(vocab)+2, 24, padding_idx=0)
            self.rec = nn.GRU(24, 24, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Linear(48,24),nn.Tanh(),nn.Linear(24,1))
        def forward(self, ids, pos, length):
            packed = nn.utils.rnn.pack_padded_sequence(self.emb(ids), length, batch_first=True, enforce_sorted=False)
            h = nn.utils.rnn.pad_packed_sequence(self.rec(packed)[0], batch_first=True)[0]
            return self.head(h[torch.arange(len(ids))[:,None],pos]).squeeze(-1)
    model = Model()
    param = sum(x.numel() for x in model.parameters())
    init_hash = sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    opt = torch.optim.AdamW(model.parameters(),lr=0.003)
    model.train()
    for _ in range(200):
        ids, pos, length, label, _rows = batch(rng.sample(data["fit"], 12))
        loss = nn.functional.cross_entropy(model(ids,pos,length), label)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    metrics = {}
    with torch.no_grad():
        for name,groups in data.items():
            ids,pos,length,label,rows = batch(groups)
            est = model(ids,pos,length).argmax(1)
            ordered = [int(a)==x[1] for a,x in zip(est,rows)]
            answers = [x[2][int(a)]-x[2][1-int(a)]==x[-1] for a,x in zip(est,rows)]
            assert ordered == answers
            metrics[name] = dict(ordered=sum(ordered),answers=sum(answers), total=len(rows),
                                 paired=sum(ordered[i] and ordered[i+1] for i in range(0,len(ordered),2)),
                                 pairs=len(groups))
    return model,vocab,dict(metrics=metrics, parameters=param, init_sha256=init_hash, updates=200)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    p.add_argument("--arm",choices=("native","scrubbed"))
    p.add_argument("--seed",type=int)
    a = p.parse_args()
    start = time.monotonic()
    data = corpus()
    receipts = audit(data)
    if not a.arm:
        atomic(a.out,dict(sealed=receipts,admitted=all(receipts[k]["pairs"]>=24 for k in HELD)))
        return
    assert a.seed in (37,83)
    model,vocab,result = train(a.seed,a.arm,data)
    import torch
    checkpoint = a.out.with_suffix(".pt")
    tmp = checkpoint.with_suffix(".partial")
    torch.save(dict(model=model.state_dict(),vocabulary=vocab,arm=a.arm,seed=a.seed),tmp)
    tmp.replace(checkpoint)
    result.update(seed=a.seed, arm=a.arm, sealed=receipts, weight_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                  seconds=round(time.monotonic()-start,3))
    atomic(a.out,result)
if __name__ == "__main__":
    main()

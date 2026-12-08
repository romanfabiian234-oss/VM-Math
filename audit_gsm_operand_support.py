"""Offline diagnostic: compare emitted pointers against a checked GSM8K trace."""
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
from learned_trace_planner import MENTIONS, LIMIT, WORDS
from neural_trace_corpus import Unresolved, annotation
from train_constant_planner import batch


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    reference = read(args.data,"test")
    results = []
    for w in args.weights:
        net, vocab, cfg = load_checkpoint(w)
        if cfg.get("lexical_mode") or cfg.get("arm")!="enhanced":
            raise ValueError("diagnostic expects word-level reconciled weights")
        dictionary = {k:i for i,k in enumerate(vocab)}
        constants = tuple(Fraction(k) for k in cfg["constants"])
        active, rejected = [], Counter()
        words_of = lambda q: [dictionary.get(t,UNK) for t in tokens(q)]
        for row in reference:
            q = row["question"]
            try:
                spans, trace = annotation(q,row["answer"],word_numbers=True,constants=constants)
            except Unresolved as exc:
                rejected[str(exc)] += 1
                continue
            t = [Q,*words_of(q)]
            pos = [1+len(words_of(q[:span[0]])) for span in spans]
            if len(t)>WORDS or len(spans)>MENTIONS or max(pos)>=len(t) or len(trace)>=LIMIT:
                rejected["exceeds_checkpoint_scope"] += 1
                continue
            allowed = set()
            ambiguous = set()
            for op in trace:
                for candidates in (op.left_slots,op.right_slots):
                    allowed.update(i for i in candidates if i<len(spans))
                    if len(candidates)>1:
                        ambiguous.update(i for i in candidates if i<len(spans))
            group = "has_nonreference_mentions" if len(allowed)<len(spans) else "all_mentions_reference_compatible"
            active.append(((t,pos,[]),allowed,ambiguous,group))
        groups = {}
        for i in range(0,len(active),32):
            chunk = active[i:i+32]
            tok,pos,present,*_ = batch([row[0] for row in chunk],np.arange(len(chunk)))
            predicted = [x.argmax(-1).tolist() for x in net(tok,pos,present,LIMIT)]
            for (program,row) in zip(zip(*predicted,strict=True),chunk,strict=True):
                data, allowed, ambiguous, group = row
                op,a,b = program
                seen = set()
                for action,l,r in zip(op,a,b,strict=True):
                    if action==4:
                        break
                    seen.update(k for k in (l,r) if k<len(data[1]))
                c = groups.setdefault(group,Counter())
                c.update(questions=1,mentions=len(data[1]),reference_compatible=len(allowed),
                         reference_ambiguous=len(ambiguous),chosen_distinct=len(seen),
                         chosen_matching=len(seen&allowed),chose_outside_reference=int(bool(seen-allowed)),
                         exact_support=int(allowed==seen),covers_all=int(allowed<=seen),
                         has_ref_intersection=int(bool(allowed&seen)))
        results.append(dict(weights_sha256=sha256(w.read_bytes()).hexdigest(),groups=groups,excluded=rejected))
    return dict(test_questions=len(reference),test_sha256=sha256((args.data/"test.jsonl").read_bytes()).hexdigest(),
                diagnostic="one checked reference, not proof that other valid solutions cannot use a quantity",
                results=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    print(json.dumps(run(p.parse_args()),indent=2))

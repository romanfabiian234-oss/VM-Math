"""Explain root-first route errors; all references are joined after decoding."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from audit_tree_scope import catalog
from learned_goal_tree import batch_inputs,pack_question,tree_match,unroll
from train_goal_tree import restore_public


def leaf_slots(t):
    if t[0]=="number":
        return tuple(t[1])
    return leaf_slots(t[2])+leaf_slots(t[3])


def leaves_as_choices(t):
    if t[0]=="number":
        return [set(t[1])]
    return leaves_as_choices(t[2])+leaves_as_choices(t[3])


def separated(t):
    seen=set()
    for aliases in leaves_as_choices(t):
        if seen&aliases: return False
        seen|=aliases
    return True


def measure(tree,ref):
    c=Counter()
    if tree[1]==ref[1]:
        c["root_correct"]+=1
        left,right=tree_match(tree[2],ref[2]),tree_match(tree[3],ref[3])
        if ref[1] in (0,2):
            swap=(tree_match(tree[2],ref[3]),tree_match(tree[3],ref[2]))
            if sum(swap)>int(left)+int(right): left,right=swap
        c["both_children_at_correct_root"]+=int(left and right)
        c["one_child_at_correct_root"]+=int(left^right)
        c["neither_child_at_correct_root"]+=int(not left and not right)
    if separated(ref):
        c["reference_distinct_leaf_rows"]+=1
        c["predict_repeated_in_distinct_rows"]+=int(len(set(leaf_slots(tree)))<len(leaf_slots(tree)))
    return c


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    parts,_=catalog(a.gsm,("held",))
    rows=parts["held"]
    results={}
    combos=[]
    for path in a.weights:
        net,v,cfg=restore_public(path)
        vocab=dict(zip(v,range(len(v)),strict=True))
        count=Counter()
        correct=set()
        for i in range(0,len(rows),48):
            group=rows[i:i+48]
            inputs=batch_inputs([pack_question(q,vocab) for _,q,_,_ in group])
            preds=[unroll(s)[1] for s in net.free(*inputs)]
            for row,guess in zip(group,preds,strict=True):
                correct.update([row[0]] if tree_match(guess,row[-1]) else [])
                count.update(measure(guess,row[-1]))
        key=f'{cfg["seed"]}:{cfg["route"]}'
        results[key]=dict(counts=count,correct_rows=sorted(correct))
    for seed in (37,83):
        a,b=[set(results[f"{seed}:{r}"]["correct_rows"]) for r in ("previous","parent")]
        combos.append(dict(seed=seed,previous=len(a),parent=len(b),either=len(a|b),both=len(a&b)))
    return dict(held_rows=len(rows),results=results,oracle_either_tree=combos)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",type=Path,nargs=4)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

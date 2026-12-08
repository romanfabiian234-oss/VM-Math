"""Offline arithmetic-scope audit for the 400 frozen VM-Math generated pairs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from random import Random
import re

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_trace_planner import LIMIT,MENTIONS
from neural_first_branch import CORE,encode_examples
from neural_trace_corpus import mentions

HERE = Path(__file__).resolve().parent
CK = HERE / "checkpoints"
PIN = "493d7bf19b53bcab0c731ce7b9ba16bfb69becdc65c4971dc7491991ec1aad47"


def sample(raw):
    assert sha256(raw).hexdigest()==PIN
    grouped=defaultdict(list)
    for line in raw.splitlines():
        row=json.loads(line)
        grouped[row["family"]].append(row)
    r=Random(601985)
    return [(k,r.sample(grouped[k],100)) for k in sorted(grouped)]


def typed(row, gen, constants, repeated):
    family=gen.FAMILIES.index(row["family"])
    i,j=row["body_style"],row["question_style"]
    s=gen.INDEX[family][i]
    text=row["queries"][0]["question"]
    numbers=tuple(map(int,re.findall(r"\d+",text)))
    assert len(s)==len(numbers)
    lookup={chr(97+slot):k for k,slot in enumerate(s)}
    fields={letter:numbers[k] for letter,k in lookup.items()}
    possible=[]
    for x,y in gen.NAMES:
        values=dict(fields,x=x,y=y)
        b=gen.BODY[family][i].format(**values)
        qs=[b+" "+q.format(**values) for q in gen.ASK[family][j]]
        if set(qs)=={q["question"] for q in row["queries"]}:
            possible.append(qs)
    assert possible and all(qs==possible[0] for qs in possible)
    qleft,qright=possible[0]
    aa,bb=lookup["a"],lookup["b"]
    cc,dd=lookup.get("c"),lookup.get("d")
    two=(MENTIONS+constants.index(2)) if 2 in constants else None
    left,right=(
        ([(0,aa,bb)],[(1,cc,dd)]) if family==0 else
        ([(2,aa,bb)],[(2,cc,dd)]) if family==1 else
        ([(2,aa,bb)],[(2,aa,bb),(0,CORE,cc)]) if family==2 else
        ([(2,aa,bb)],[(0,aa,bb),(0,CORE,CORE)] if repeated or two is None else [(0,aa,bb),(2,CORE,two)])
    )
    plans=[left if q["question"]==qleft else right for q in row["queries"]]
    for q in row["queries"]: assert q["question"] in (qleft,qright)
    bound=[]
    for q,p in zip(row["queries"],plans,strict=True):
        qs=q["question"]
        observed=mentions(qs,words=True)
        literal_slots=[idx for idx,(span,_) in enumerate(observed) if qs[slice(*span)].isdigit()]
        assert tuple(observed[idx][1] for idx in literal_slots)==numbers
        def bind(ix):
            return literal_slots[ix] if ix<len(numbers) else ix
        p=[(op,bind(x),bind(y)) for op,x,y in p]
        bound.append((p+[(4,0,0)]*(LIMIT-len(p)),tuple(v for _,v in observed)))
    return bound


def scope(plan,nums,consts,expected):
    mem={i:n for i,n in enumerate(nums)}
    mem.update({MENTIONS+i:n for i,n in enumerate(consts)})
    last=None
    for j,(op,x,y) in enumerate(plan):
        if op==4:
            return last==expected
        if x not in mem or y not in mem:
            return False
        a,b=mem[x],mem[y]
        if not all(n.denominator==1 and 0<=n<10**8 for n in (a,b)):
            return False
        last=(a+b,a-b,a*b)[op]
        if not 0<=last<10**8:
            return False
        mem[CORE+j]=last
    return False


def run(held, generator, repeated=False, ck=CK):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec=importlib.util.spec_from_file_location("paired_data_generator",generator)
    gen=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    core_path=ck/"neural-digit37-pairs.npz"
    core=arithmetic(core_path)
    ranked=Ranker()
    with np.load(ck/"neural-division-select37.npz",allow_pickle=False) as z:
        assert json.loads(str(z["metadata"]))["base_sha256"]==sha256(core_path.read_bytes()).hexdigest()
        ranked.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    _,v,cfg=load_checkpoint(ck/"neural-triplet-reconciled37-step2400.npz")
    _,v2,cfg2=load_checkpoint(ck/"neural-triplet-reconciled83-step2400.npz")
    assert v==v2 and cfg["constants"]==cfg2["constants"]
    constants=[Fraction(n) for n in cfg["constants"]]
    res={}
    for k,rs in sample(held.read_bytes()):
        ps=[]; quantities=[]; expected=[]; questions=[]
        for row in rs:
            bound=typed(row,gen,constants,repeated)
            ps.extend(p for p,_ in bound)
            quantities.extend(n for _,n in bound)
            expected.extend(Fraction(q["answer"].removeprefix("#### ")) for q in row["queries"])
            questions.extend({"question":q["question"]} for q in row["queries"])
        packed,excluded=encode_examples(questions,v)
        assert all(item[2]==quantities[item[0]] for item in packed)
        # None is used only for an offline sanity check, never for reported neural results.
        exact=replay_all(ps,quantities,constants,CORE,None,None)
        assert exact==[("finished",x) for x in expected]
        outcomes=replay_all(ps,quantities,constants,CORE,core,ranked,cache={})
        right=[status=="finished" and val==exp for (status,val),exp in zip(outcomes,expected,strict=True)]
        supported=[scope(p,n,constants,e) for p,n,e in zip(ps,quantities,expected,strict=True)]
        counts=Counter(st for st,_ in outcomes)
        pair=lambda arr:sum(x and y for x,y in zip(arr[::2],arr[1::2],strict=True))
        in_scope=[x and i not in excluded for i,x in enumerate(supported)]
        res[k]=dict(pairs=len(rs), nominal_questions=sum(in_scope), nominal_both=pair(in_scope),
                    neural_correct=sum(right),neural_both=pair(right), neural_status=counts)
    return dict(held_sha256=PIN,sampler_seed=601985, perimeter="repeated_add" if repeated else "standard",
                constants=[str(x) for x in constants], frozen_checkpoint=sha256(core_path.read_bytes()).hexdigest(),
                results=res)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("held",type=Path)
    p.add_argument("generator",type=Path)
    p.add_argument("--repeated-perimeter",action="store_true")
    p.add_argument("--checkpoints",type=Path,default=CK)
    a=p.parse_args()
    print(json.dumps(run(a.held,a.generator,a.repeated_perimeter,a.checkpoints),indent=2))

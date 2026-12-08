"""Score a trained constant planner on raw official questions, without gold programs."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from random import Random
from pathlib import Path
import time

import numpy as np
import torch

from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_gsm_baseline import Q as PROMPT,UNK,read,separate,tokens
from learned_trace_planner import MENTIONS,LIMIT,WORDS
from neural_trace_corpus import mentions
from train_constant_planner import ConstantFactor,CORE,batch


def goal_pairs():
    rng=Random(751703)
    out=[]
    for i in range(192):
        x,y=("Nora","Sam") if i%2 else ("Luis","Ella")
        a,b=rng.sample(range(20,64),2)
        k,l=rng.sample(range(3,16),2)
        if i%3==0:
            story=f"{x} began with {a} marbles and gave away {k}. {y} began with {b} and won {l} more."
            which="What is the number of marbles that {} has now?"
            gold=a-k,b+l
        elif i%3==1:
            story=f"{x} practiced for {a} minutes. {y} practiced for {b} minutes. Then {x} practiced {k} more minutes and {y} practiced {l} more minutes."
            which="How many minutes did {} practice in all?"
            gold=a+k,b+l
        else:
            story=f"{x} has {a} packets of {k} seeds. {y} has {b} packets of {l} seeds."
            which="How many seeds does {} have altogether?"
            gold=a*k,b*l
        if gold[0]==gold[1]:
            continue
        if i%4:
            for person,t in zip((x,y),gold,strict=True):
                out.append(dict(question=story+" "+which.format(person),answer=f"#### {t}"))
        else:
            out.append(dict(question=story+" "+which.format(x),answer=f"#### {gold[0]}"))
            out.append(dict(question=story+f" The shop listed item code {rng.randrange(100,900)}. "+which.format(x),
                            answer=f"#### {gold[0]}"))
    return out


def contrast():
    rng=Random(702181)
    out=[]
    for j in range(180):
        a,b=rng.sample(range(2,17),2)
        x,y=("Eric","Claire") if j%2 else ("Liam","Maya")
        year=rng.randrange(2001,2020)
        template=j%4
        if template==0:
            body=f"In {year}, {x} walked for {a} hours and {y} walked for {b} hours."
            ask="How many minutes did {} walk?"
            values=(a*60,b*60)
        elif template==1:
            body=f"{x} reads {a} pages every day, while {y} reads {b} pages every day."
            ask="How many pages does {} read in a full week?"
            values=(a*7,b*7)
        elif template==2:
            body=f"{x} orders {a} dozen eggs. {y} orders {b} dozen eggs."
            ask="What is the number of eggs ordered by {}?"
            values=(a*12,b*12)
        else:
            value=100*rng.randrange(2,11)
            body=f"{x} and {y} both start with {value} dollars. {x} receives {a} percent more and {y} receives {b} percent more."
            ask="How many extra dollars does {} receive?"
            values=(value*a//100,value*b//100)
        for n,k in zip((x,y),values):
            out.append({"question":body+" "+ask.format(n),"answer":f"#### {k}"})
    return out


def load_checkpoint(params):
    with np.load(params,allow_pickle=False) as z:
        vocab=z["vocab"].tolist()
        contract=json.loads(str(z["metadata"]))
        if "attention_passes" in contract:
            from learned_recurrent_attention import AttentiveFactor
            net=AttentiveFactor(len(vocab),contract["arm"]=="enhanced",contract["attention_passes"])
        elif "query_reread" in contract:
            from learned_query_rereader import QueryRereader
            net=QueryRereader(vocab,contract["query_reread"])
        elif "paired_context" in contract:
            from learned_paired_context import PairedContext
            net=PairedContext(vocab,contract["paired_context"],contract.get("triplet_width",96))
        elif "quantity_context_route" in contract:
            from learned_quantity_context import QuantityContext
            net=QuantityContext(vocab,contract["quantity_context_route"],d=contract.get("triplet_width",96))
        elif "triplets" in contract:
            from learned_operation_triplets import OperationTriplets
            net=OperationTriplets(len(vocab),contract["arm"]=="enhanced",contract["triplets"]=="reconciled",
                                  d=contract.get("triplet_width",96),support=contract.get("support_route"),
                                  kind_mode=contract.get("operand_kind"),step_reading=contract.get("step_reading"),
                                  quantity_head=bool(contract.get("typed_quantity_supervision")),
                                  rationale_head=bool(contract.get("authentic_rationale_observer")),
                                  value_head=bool(contract.get("latent_value_observer")))
        elif "stop_hazard" in contract:
            from learned_stop_hazard import StopHazard
            net=StopHazard(len(vocab),contract["stop_hazard"]=="linked")
        elif "joint_operands" in contract:
            from learned_joint_operands import JointFactor
            net=JointFactor(len(vocab),contract["arm"]=="enhanced")
        elif "goal_link" in contract:
            from learned_goal_link import GoalLink
            net=GoalLink(vocab)
        elif "goal_focus" in contract:
            from learned_goal_focus import GoalFocus
            net=GoalFocus(vocab,contract["goal_focus"]=="question")
        else:
            net=ConstantFactor(len(vocab),contract["arm"]=="enhanced")
        net.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files if k not in {"vocab","metadata"}})
    return net.eval(),vocab,contract


@torch.no_grad()
def evaluate(params,qset,core,division,*,pairs=False,with_indices=False,arith_cache=None,
             offline=True,loaded=None,batch_size=40,trace_audit=False,batch_predict=None,
             batch_observer=None,with_finished_indices=False):
    if not 1<=batch_size<=96 or core is None and not offline:
        raise ValueError("invalid neural evaluation conditions")
    net,vocab,contract=load_checkpoint(params) if loaded is None else loaded
    dictionary={w:i for i,w in enumerate(vocab)}
    lexical=contract.get("lexical_mode")
    if lexical:
        from neural_open_lexicon import CAP,encode
        limit=CAP
        def words_of(text):
            return encode(text,dictionary,lexical)
    else:
        limit=WORDS
        def words_of(text):
            return [dictionary.get(w,UNK) for w in tokens(text)]
    use=contract["arm"]=="enhanced"
    constants=[Q(z) for z in contract["constants"]] if use else []
    bank=[]
    if arith_cache is None:
        arith_cache={}
    modes=(("neural",core),("offline_verify",None)) if offline else (("neural",core),)
    outcomes={mode:set() for mode,_ in modes}
    result={mode:Counter() for mode in outcomes}
    finished={mode:set() for mode in outcomes}
    trace_counts=Counter()
    for j,row in enumerate(qset):
        q=row["question"]
        digits=mentions(q,words=contract["arm"]!="literal")
        u=[PROMPT,*words_of(q)]
        if not 1<=len(digits)<=MENTIONS or len(u)>limit:
            for k in result:
                result[k]["input_out_of_scope"]+=1
            continue
        idx=[1+len(words_of(q[:l])) for (l,_),_ in digits]
        if max(idx)>=len(u):
            for k in result:
                result[k]["input_out_of_scope"]+=1
            continue
        bank.append((j,(u,idx,[]),tuple(val for _,val in digits)))
    for k in range(0,len(bank),batch_size):
        part=bank[k:k+batch_size]
        data=[x[1] for x in part]
        tok,pos,used,*_=batch(data,np.arange(len(data)))
        pred=(net(tok,pos,used,LIMIT) if batch_predict is None else
              batch_predict(tok,pos,used,LIMIT,tuple(qset[i]["question"] for i,_,_ in part)))
        success=[x.argmax(-1).tolist() for x in pred]
        programs=[tuple(zip(*trace,strict=True)) for trace in zip(*success,strict=True)]
        if batch_observer is not None:
            batch_observer(tuple(i for i,_,_ in part),pred,programs,tok,used)
        shapes={}
        if trace_audit:
            from neural_trace_metrics import compare_shape
            for (i,_,_),prog in zip(part,programs,strict=True):
                shapes[i]=compare_shape(prog,qset[i].get("reference_operator_ids"))
                trace_counts.update(shapes[i])
        for mode,active in modes:
            results=replay_all(programs,[row[2] for row in part],constants,CORE,active,division,cache=arith_cache if active is not None else None)
            for (tag,pred),(i,_,_) in zip(results,part,strict=True):
                result[mode][tag]+=1
                if with_finished_indices and tag=="finished":finished[mode].add(i)
                try:
                    gold=Q(separate(qset[i]["answer"])[1]) if "answer" in qset[i] else None
                except (ValueError,ZeroDivisionError):
                    gold=None
                if tag=="finished" and gold is not None and pred==gold:
                    result[mode]["correct"]+=1
                    outcomes[mode].add(i)
                    if mode=="neural" and shapes.get(i):
                        trace_counts.update({"answer_correct_"+k:v for k,v in shapes[i].items()})
    if pairs:
        for mode in result:
            result[mode]["both_in_pairs"]=sum(j in outcomes[mode] and j+1 in outcomes[mode]
                                               for j in range(0,len(qset),2))
    res=dict(questions=len(qset),weights_sha256=sha256(params.read_bytes()).hexdigest(),
             counters=result,config=contract)
    if trace_audit:
        res["neural_trace_shape"]=trace_counts
    if with_indices:
        res["verified_indices"]={k:sorted(v) for k,v in outcomes.items()}
    if with_finished_indices:
        res["finished_indices"]={k:sorted(v) for k,v in finished.items()}
    return res


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    probes=p.add_mutually_exclusive_group()
    probes.add_argument("--contrast",action="store_true")
    probes.add_argument("--goal-pairs",action="store_true")
    probes.add_argument("--goal-swap-holdout",action="store_true")
    probes.add_argument("--goal-swap-fresh",action="store_true")
    probes.add_argument("--natural-numeric-pairs",action="store_true")
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("--spelling-slices",action="store_true")
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--paired-deltas",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    d=Ranker()
    with np.load(args.division,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(args.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic model")
        d.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    synthetic=args.goal_swap_holdout or args.goal_swap_fresh
    if args.natural_numeric_pairs:
        from neural_numeric_variants import corpus
        _,_,_,natural=corpus(args.data,keep_records=True)
        q=natural["structure"]
    elif synthetic:
        from learned_gsm_baseline import vocabulary
        from neural_contrast_corpus import pairs
        q=[]
        v,_=vocabulary(read(args.data,"train"))
        pairs(v,480,False,792413 if args.goal_swap_fresh else 605733,records=q)
    else:
        q=contrast() if args.contrast else goal_pairs() if args.goal_pairs else read(args.data,"test")
    f=arithmetic(args.arithmetic)
    t=time.perf_counter()
    cache={}
    result=[]
    first=None
    for k in args.weights:
        model=evaluate(k,q,f,d,pairs=args.contrast or args.goal_pairs or synthetic or args.natural_numeric_pairs,
                       with_indices=synthetic or args.spelling_slices or args.natural_numeric_pairs or args.paired_deltas,arith_cache=cache)
        good={m:set(v) for m,v in model.pop("verified_indices",{}).items()}
        if args.paired_deltas:
            from neural_paired_metrics import paired_changes
            if first is None:
                first=good["neural"]
            model["paired_against_first"]=paired_changes(first,good["neural"])
        if args.spelling_slices:
            with np.load(k,allow_pickle=False) as z:
                vocab=set(z["vocab"])
            changed={i for i,row in enumerate(q) if any(
                w.isalpha() and w.isascii() and len(w)<=28 and w not in vocab
                for w in tokens(row["question"]))}
            model["spelling_slices"]={
                "unknown_word":dict(rows=len(changed),**{m:len(v&changed) for m,v in good.items()}),
                "all_known":dict(rows=len(q)-len(changed),**{m:len(v-changed) for m,v in good.items()}),
            }
        if args.natural_numeric_pairs:
            model["numeric_pair_slices"]={m:dict(original=sum(i%2==0 for i in v),
                                                  variant=sum(i%2==1 for i in v))
                                           for m,v in good.items()}
        if synthetic:
            eligible={j for j in range(0,len(q),2)
                      if all(Q(separate(q[i]["answer"])[1])>=0 for i in (j,j+1))}
            model["nonnegative_answer_pairs"]={
                "pairs":len(eligible),
                **{m:sum(j in v and j+1 in v for j in eligible) for m,v in good.items()},
            }
        result.append(model)
    print(json.dumps(dict(evaluations=result,wall_seconds=time.perf_counter()-t),indent=2))

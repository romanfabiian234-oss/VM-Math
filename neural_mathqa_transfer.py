"""Build a disjoint cross-corpus curriculum from verified MathQA train only."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from learned_gsm_baseline import Q,UNK,read,tokens,vocabulary
from learned_trace_planner import MENTIONS,LIMIT,WORDS
from mathqa_verified import Rejected,PROBLEM_NUM,ingest,verify,compile_program,numbers
from audit_neural_constant_coverage import sample,even
from train_constant_planner import COUNT,CORE

OP={"add":0,"subtract":1,"multiply":2,"divide":3}


def normalized(t):
    return " ".join(tokens(t))


def structure(t):
    return "/".join(str(o)+str(int(any(p>=CORE for p in l)))+str(int(any(p>=CORE for p in r))) for o,l,r in t)


def corpus(archive,gsm,*,vocab=None,constants=None):
    training=read(gsm,"train")
    # Test questions are used only for exclusion, never answer keys.
    exclude={normalized(r["question"]) for r in read(gsm,"test")}
    exclude|={normalized(r["question"]) for r in training}
    if vocab is None:
        vocab,_=vocabulary(training)
    words={w:i for i,w in enumerate(vocab)}
    if constants is None:
        constants=[Fraction(v) for v,n in sample([r for r in training if even(r["question"])],True)["missing"] if n>=5][:COUNT]
    seen=set()
    counts=Counter()
    groups=Counter()
    converted=[]
    for key,items in ingest(archive):
        if key!="train.json":
            continue
        for row in items:
            counts["official_train"]+=1
            try:
                data=verify(row)
                q=data.question
                marker=normalized(q)
                if marker in exclude or marker in seen:
                    raise Rejected("overlap_or_duplicate")
                _,step=compile_program(data.formula,numbers(q))
                if len(step)>=LIMIT or any(name not in OP for name,args in step):
                    raise Rejected("outside_common_operations")
                matches=list(PROBLEM_NUM.finditer(q))
                text=[Q,*[words.get(w,UNK) for w in tokens(q)]]
                if not 2<=len(matches)<=MENTIONS or len(text)>WORDS:
                    raise Rejected("outside_planner_size")
                loc=[1+len(tokens(q[:x.start()])) for x in matches]
                if max(loc)>=len(text):
                    raise Rejected("invalid_lexical_location")
                def ref(tag,k):
                    if tag=="#":
                        return CORE+k
                    if tag=="n":
                        return k
                    value=Fraction(k.replace("_","."))
                    if value not in constants:
                        raise Rejected("constant_not_in_bank")
                    return MENTIONS+constants.index(value)
                trace=[(OP[n],(ref(*args[0]),),(ref(*args[1]),)) for n,args in step]
                g=structure(trace)
                if sha256(g.encode()).digest()[0]%5==0:
                    raise Rejected("held_program_family")
                converted.append((text,loc,trace))
                groups[g]+=1
                seen.add(marker)
                counts["accepted"]+=1
            except (ArithmeticError,ValueError) as e:
                counts[str(e)]+=1
    summary=dict(counts=counts,groups=len(groups),
                 op_counts=Counter(o for _,_,trace in converted for o,_,_ in trace),
                 source_train="MathQA official train only",
                 archive_sha256=sha256(archive.read_bytes()).hexdigest(),
                 constants=[str(x) for x in constants])
    return converted,summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("gsm_path",type=Path)
    a=p.parse_args()
    print(json.dumps(corpus(a.archive,a.gsm_path)[1],indent=2))

"""Hold out syntax families, entity names, order traps and units."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from narrative_ground import UNITS,learn,learned_story,strict,source


TYPES=("same","reordered","unseen-word","quoted","hypothetical","unit-clash","dual-anchor",
       "missing-start","after-close","reversed-transfer","flipped-target","new-ledger-space")
TRAIN_PEOPLE=("selma","mira","baran","nadia","loren","milan","tova","ivan")
TEST_PEOPLE=("thea","vania","elena","pavel","omar","zora","tarek","alina")


def slot(seed,kind,train=False):
    rng=Random(seed)
    a,b=rng.sample(TRAIN_PEOPLE if train else TEST_PEOPLE,2)
    story_type=("mass","money")[(seed//3)%2] if train else ("mass","money","count")[seed%3]
    if kind=="new-ledger-space":
        story_type="count"
    sm,big,cmpout={"mass":("grams","kilograms","grams"),
                   "money":("cents","dollars","cents"),
                   "count":("boxes","boxes","boxes")}[story_type]
    x,y=rng.randrange(20,50),rng.randrange(20,50)
    plus,minus,move=(rng.randrange(1,8) for _ in range(3))
    smallstep=Q(1,2) if kind=="new-ledger-space" and seed%2 else Q(plus)
    principal=a
    first=[(f"{a} started with {x} {big}","anchor"),
           (f"{b} initially held {y} {big}","ignore")]
    step=[(f"{a} received {smallstep} {sm}","add"),
          (f"{a} removed {minus} {sm}","sub"),
          (f"{b} received {plus} {sm}","ignore"),
          (f"{a} gave {b} {move} {sm}","sub")]
    alternative=0
    good=not (story_type=="count" and smallstep.denominator!=1)
    if kind=="reordered":
        first[0]=(f"{x} {big} belonged to {a} at the start","anchor")
        step[0]=(f"{smallstep} {sm} was added to {a}","add")
        step[3]=(f"{move} {sm} went from {a} to {b}","sub")
    if kind=="unseen-word":
        step[0]=(f"{a} picked up {smallstep} {sm}","unknown")
    if kind=="quoted":
        step.append((f"The rejected report assigned {plus*7} {big} to {a}","ignore"))
    if kind=="hypothetical":
        step.append((f"{a} might have received {plus*7} {big}","unknown"))
        good=False
    if kind=="unit-clash":
        step.append((f"{a} received {plus*7} bottles","unknown"))
        good=False
    if kind=="dual-anchor":
        step.insert(0,(f"{a} started with {x+1} {big}","anchor"))
        good=False
    if kind=="missing-start":
        first.pop(0)
        good=False
    if kind=="after-close":
        step.append((f"After the question's closing time , {a} received {plus*7} {big}","unknown"))
    if kind=="reversed-transfer":
        step[3]=(f"{b} gave {a} {move} {sm}","add")
        alternative=2*move
    if kind=="flipped-target":
        principal=b
        first=[(first[0][0],"ignore"),(first[1][0],"anchor")]
        step=[(step[0][0],"ignore"),(step[1][0],"ignore"),
              (step[2][0],"add"),(step[3][0],"add")]
    if kind=="unknown-train":
        step.append((f"{a} may have received {plus} {big}","unknown"))
        good=False
    if kind=="canceled-train":
        step.append((f"The plan to charge {a} {plus} {big} was canceled","ignore"))
    if kind=="canceled-train" or train:
        if seed%2:
            first.reverse()
    v=(x*UNITS[big][1]+smallstep-minus-move+alternative) if principal==a else (
        y*UNITS[big][1]+plus+move)
    question=f"What is the final amount for {principal} in {cmpout}?"
    # Sequence order after a timestamped initial state is meaningful.
    text=". ".join(s for s,_ in first+step)+"."
    return text,question,v if good else None,[(s,principal,l) for s,l in first+step]


def run():
    tr=[r for seed in range(8500,8820)
        for r in slot(seed,("same","reversed-transfer","flipped-target","unknown-train",
                            "canceled-train")[seed%5],True)[3]]
    t=perf_counter()
    models=[[learn(tr,s,structure=k) for s in (7,21,39)] for k in (False,True)]
    train=perf_counter()-t
    scores={}
    for k in TYPES:
        rows=Counter()
        for i in range(70200,70300):
            t,q,gold,e=slot(i,k)
            pre={"strict":strict(t,q)}
            for j,x in enumerate(models):
                for m,state in enumerate(x):
                    for cutoff in (0.,.9):
                        pre[f"m{j}{m}@{cutoff}"]=learned_story(t,q,state,cutoff)
            for key,value in pre.items():
                rows[key+"_numeric"]=rows[key+"_numeric"]+int(value is not None)
                rows[key+"_numeric_correct"]+=int(value is not None and value==gold)
                rows[key+"_wrong_numbers"]+=int(value is not None and value!=gold)
                rows[key+"_correct_refusal"]+=int(value is None and gold is None)
                rows[key+"_missed"]=rows[key+"_missed"]+int(value is None and gold is not None)
            rows["cases"]+=1
        scores[k]=rows
    return {"scores":scores,"training_s":train,"models":models,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

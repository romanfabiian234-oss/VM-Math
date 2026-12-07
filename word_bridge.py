"""Experimental English plan classifier plus exact arithmetic. No general solver."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from hashlib import blake2s, sha256
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np
from train import atomic_npz

LABELS=("add","sub","mul","share","discount","saving","tax","reject")
NUM=re.compile(r"(?<![\w.])[+-]?\d{1,8}(?:\.\d{1,5})?(?!\w|\.\d)\s*%?")
TOK=re.compile(r"[a-z]+|<n[01]>|<percent>")
D=768
H=32

# The held-out unit is an entire scaffold, not a random numeric rendering.
TPL={
"add":(
 ("The first box has {a} beads and the second has {b} beads. How many beads in all?",
  "One team scored {a} points. Another scored {b} points. What was their combined score?",
  "A shelf held {a} books. Add {b} more. Find the new count.",
  "Put {a} stones together with {b} other stones. How many altogether?"),
 ("Lina found {a} shells on Monday and {b} the next day. Give the total.",),
 ("The north pond has {a} ducks while the south pond has {b}. Count the ducks across both ponds.",
  "A shop received {a} mugs in the morning and a further {b} by evening. How large were the two deliveries taken together?")),
"sub":(
 ("There were {a} marbles and {b} were taken away. How many remain?",
  "A train has {a} riders and {b} leave at the next stop. How many are left?",
  "You had {a} points and lost {b} of them. What do you have now?",
  "Subtract {b} from a starting balance. The starting balance is listed first: {a}."),
 ("A jar contained {a} sweets. Remove {b}. Find the remainder.",),
 ("A gardener picked {a} apples; {b} were spoiled and thrown out. How many survived?",
  "A file occupied {a} units before deletion freed {b} units. Give the still occupied space.")),
"mul":(
 ("There are {a} boxes with {b} pens in each box. How many pens?",
  "A driver covers {a} miles per hour for {b} hours. Find the distance.",
  "Each of {a} packs contains {b} cards. How many cards in total?",
  "Buy {a} items costing {b} dollars apiece. What is the cost?"),
 ("There are {a} identical bags, each holding {b} balloons. Find the total.",),
 ("A machine completes {a} units per minute throughout {b} minutes. Determine its output.",
  "There are {a} rows of seats, all with occupancy {b}. What is the attendance?")),
"share":(
 ("Split {a} cookies equally among {b} children. How many per child?",
  "Divide {a} dollars equally between {b} people. Find one share.",
  "There are {a} liters for {b} identical containers. How much in each?",
  "Share {a} cakes evenly among {b} tables. Find the amount per table."),
 ("Distribute {a} ribbons evenly to {b} groups. How many for one group?",),
 ("The same amount goes to every one of {b} teams. A total of {a} credits is available. Give the allocation to a single team.",
  "{a} kilograms of grain are allocated in equal portions to {b} sacks. What is the mass of a portion?")),
"discount":(
 ("An item costs {a} dollars before a {b}% discount. What is the final price?",
  "A coat is {a} dollars at list price, reduced by {b}%. How much do you pay?",
  "{b}% off a retail price of {a} dollars. What do you pay?",
  "Take {b}% off a ticket priced at {a} dollars. Find the sale price."),
 ("The catalog lists {a} dollars. After a {b}% markdown, what is the new price?",),
 ("The seller knocks {b}% off the old tag, which read {a} dollars. Give the amount due.",
  "The regular charge is {a} dollars, and a coupon cuts it by {b}%. What goes on the final bill?")),
"saving":(
 ("An item costs {a} dollars before a {b}% discount. What is the amount saved?",
  "{a} dollars at list price, reduced by {b}%. How much do you save?",
  "{b}% off a retail price of {a} dollars. What is the discount amount?",
  "Take {b}% off a ticket priced at {a} dollars. Find the savings."),
 ("A tablet costs {a} dollars with a {b}% markdown. Report only the amount of the markdown.",),
 ("The seller knocks {b}% off the old tag, which read {a} dollars. Give the difference between old and new prices.",
  "The regular charge is {a} dollars, and a coupon cuts it by {b}%. How much of the original bill is waived?")),
"tax":(
 ("An item is {a} dollars before {b}% tax. Find the total price.",
  "A hotel charges {a} dollars plus {b}% tax. How much is due?",
  "The receipt adds {b}% tax to a subtotal of {a} dollars. Find the total.",
  "A charge of {a} dollars rises by {b}%. Give the new value."),
 ("On a bill of {a} dollars add a {b}% surcharge. Find the new total.",),
 ("A fee equal to {b}% of the original {a} dollars goes on top. Give the grand total.",
  "The base amount is {a} dollars; the rate of the additional levy is {b}%. Determine the gross charge.")),
"reject":(
 ("Is {a} to the power of {b} prime?",
  "Give the determinant of a matrix with dimensions {a} and {b}.",
  "Solve a quadratic with coefficients {a} and {b}.",
  "Find the probability of exactly {a} tails in {b} coin tosses."),
 ("Is the least common multiple of {a} and {b} even?",
  "A machine starts with {a} units and each day loses {b}%. Find the amount after one week."),
 ("The wholesale cost was {a} dollars before a price cut of {b}%. What was the seller's profit?",
  "A car averaged {a} miles per gallon on {b} gallons. What was its average speed?",
  "The advertised markdown was {b}% and the cost after it was {a} dollars. What was the price before it?"))
}

# Inverse-order reasoning is supported only where a percent marker identifies roles.
# Swap wording of non-percent examples for which roles would otherwise silently flip.
TPL["sub"]=(TPL["sub"][0][:3]+("A drawer had {a} coins before {b} were removed. Count those still in the drawer.",),*TPL["sub"][1:])
TPL["share"]=(TPL["share"][0],TPL["share"][1],(
 "A total of {a} credits is available; the same amount goes to each of {b} teams. Give the allocation to a single team.",
 TPL["share"][2][1]))

@dataclass(frozen=True)
class Example:
    text:str
    label:str
    group:str
    gold:str|None


def execute(label, nums, pc):
    if len(nums)!=2: return None
    if label in ("discount","saving","tax"):
        if sum(pc)!=1:return None
        rate,price=(nums if pc[0] else nums[::-1])
        if not 0<=rate<=100:return None
        scale=rate/100
        return price*({"discount":1-scale,"saving":scale,"tax":1+scale}[label])
    if any(pc):return None
    a,b=nums
    if label=="add":return a+b
    if label=="sub":return a-b
    if label=="mul":return a*b
    if label=="share" and b!=0:return a/b
    return None


def parse(text):
    # Reject digit spans in amounts we cannot isolate (e.g. 1,000 or incomplete decimals).
    if (len(text)>500 or re.search(r"\d,\d|\d/\d",text)
            or re.search(r"\bpercent\b|\d[xX]|[\w.]\d",re.sub(NUM," ",text),re.I)):
        return "",(),()
    nums=[];pc=[]
    def sub(m):
        raw=m[0].strip()
        percent=raw.endswith("%")
        nums.append(Fraction(raw.rstrip("%").strip()))
        pc.append(percent)
        return f" <n{len(nums)-1}> "+("<percent> " if percent else "")
    out=NUM.sub(sub,text.lower())
    if re.search(r"\d",re.sub(r"<n\d+>","",out)) or len(nums)!=2:
        return "",(),()
    return out,tuple(nums),tuple(pc)


def oracle(label,a,b):
    # Numeric targets use source roles (not the inference extraction result).
    if label=="reject":return None
    if label=="add":return str(Fraction(sum((a,b))))
    if label=="sub":return str(Fraction(a+-b))
    if label=="mul":return str(sum(Fraction(a) for _ in range(b)))
    if label=="share":return str(Fraction(a,b))
    if label=="discount":return str(Fraction(a*(100-b),100))
    if label=="saving":return str(Fraction(a*b,100))
    if label=="tax":return str(Fraction(a*(100+b),100))
    raise ValueError(label)


def panel(split,count):
    rng=random.Random([2399,9381,8311][split])
    for label,parts in TPL.items():
        for j,s in enumerate(parts[split]):
            for i in range(count):
                b=rng.randint(2,70)
                a=rng.randint(100,600) if split<2 else rng.randint(701,999)
                yield Example(s.format(a=a,b=b),label,f"{split}:{label}:{j}",oracle(label,a,b))


def encode(text,role):
    text,_,_=parse(text)
    # Values are masked: recognition learns text and roles, not the numerical answers.
    tokens=TOK.findall(text)
    x=np.zeros(D,np.float32)
    def add(key,v):
        n=int.from_bytes(blake2s(key.encode(),digest_size=4).digest(),"little")
        x[(n>>1)%D]+=v if n&1 else -v
    for t in tokens:
        add("w"+t,1)
        if role and t.isalpha():
            for i in range(len(t)-2):add("c"+t[i:i+3],.20)
    if role:
        for a,b in zip(tokens,tokens[1:]):add("b"+a+" "+b,1)
        for j,t in enumerate(tokens):
            if t.startswith("<n"):
                for u in tokens[max(0,j-3):j]:add("l"+t+u,.5)
                for u in tokens[j+1:j+4]:add("r"+t+u,.5)
    return x/max(1,float(np.linalg.norm(x)))


def fit(data,seed,role):
    x=np.stack([encode(d.text,role) for d in data]); y=np.array([LABELS.index(d.label) for d in data])
    rng=np.random.default_rng(seed)
    A=rng.normal(0,.13,(D,H)).astype("float32"); B=rng.normal(0,.13,(H,len(LABELS))).astype("float32")
    bias=np.zeros(len(LABELS),np.float32)
    for _ in range(500):
        idx=rng.integers(0,len(data),size=64)
        z=x[idx]; h=np.tanh(z@A); p=softmax(h@B+bias)
        p[np.arange(len(idx)),y[idx]]-=1; p/=len(idx)
        grad=(p@B.T)*(1-h*h)
        A-=.18*(z.T@grad); B-=.18*(h.T@p); bias-=.18*p.sum(0)
    return A,B,bias


def softmax(z):
    v=np.exp(z-z.max(1,keepdims=True)); return v/v.sum(1,keepdims=True)


def scores(data,weights,role):
    x=np.stack([encode(d.text,role) for d in data])
    a,b,c=weights
    return softmax(np.tanh(x@a)@b+c)


def keyword(text):
    t,n,p=parse(text)
    if len(n)!=2:return "reject"
    if re.search("prime|probability|matrix|quadratic|least common|profit|after one week|average speed|price before",t):
        return "reject"
    if any(p):
        if re.search("tax|surcharge|rises|levy|fee equal",t):return "tax"
        if re.search("save|savings|saved|discount amount|amount of the markdown|difference|waived",t):return "saving"
        return "discount" if re.search("discount|markdown|coupon|reduced|off",t) else "reject"
    if re.search("share|equally|evenly|portions|single team",t):return "share"
    if re.search("each|per minute|per hour|occupancy|apiece",t):return "mul"
    if re.search("survived|remain|left|lost|occupied|removed|remainder",t):return "sub"
    if re.search("together|combined|total|across|altogether|new count",t):return "add"
    return "reject"


def summarize(data,routes):
    ret=correct=unsupported=unsupported_ret=correct_reject=route_hits=0
    rows=[]
    for item,r in zip(data,routes,strict=True):
        _,n,pc=parse(item.text); ans=execute(r,n,pc)
        answer=str(ans) if ans is not None else None
        route_hits+=r==item.label
        if item.gold is None:
            unsupported+=1
            unsupported_ret+=answer is not None
            correct_reject+=answer is None
        ret+=answer is not None
        correct+=answer is not None and answer==item.gold
        rows.append((item.group,item.label,r,item.gold,answer))
    return {"n":len(data),"supported":len(data)-unsupported,"exact":correct,"returned":ret,
            "unsupported":unsupported,"unsupported_returned":unsupported_ret,"correct_reject":correct_reject,
            "route_accuracy":route_hits,"groups":len({x.group for x in data}),
            "failures":[{"group":g,"label":l,"routed":r,"gold":a,"pred":b} for g,l,r,a,b in rows if a!=b][:20]}


def routes(p,threshold):
    return [LABELS[i] if np.max(row)>=threshold else "reject" for row,i in zip(p,p.argmax(1))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights-dir",type=Path)
    a=p.parse_args()
    tr,dv,te=[list(panel(i,k)) for i,k in enumerate((5,12,16))]
    t=time.perf_counter()
    heuristic=summarize(te,[keyword(x.text) for x in te])
    heuristic["batch_end_to_end_s"]=time.perf_counter()-t
    from vmmath import parse as old_parse
    old_valid=0
    for d in te:
        try:
            old_parse(d.text); old_valid+=1
        except ValueError: pass
    result={"v0_parseable":old_valid,"split_groups":[len({x.group for x in d}) for d in (tr,dv,te)],
            "freeze_sha256":sha256(repr(TPL).encode()).hexdigest(),
            "heuristic":heuristic,"models":[]}
    for role in (False,True):
        for seed in (7,23,47):
            t,c=time.perf_counter(),time.process_time()
            w=fit(tr,seed,role)
            wall,cpu=time.perf_counter()-t,time.process_time()-c
            ps=scores(dv,w,role)
            controls=[]
            for cutoff in (0.0,.4,.55,.65,.75,.85,.93,.98,1.0):
                s=summarize(dv,routes(ps,cutoff))
                if s["unsupported_returned"]<=s["unsupported"]*.10:
                    controls.append((s["exact"],-(s["returned"]-s["exact"]),-cutoff,cutoff))
            cutoff=max(controls)[3]
            te_time=time.perf_counter()
            ts=scores(te,w,role)
            gated=summarize(te,routes(ts,cutoff))
            te_wall=time.perf_counter()-te_time
            rec={"role":role,"seed":seed,"cutoff":cutoff,"ungated":summarize(te,routes(ts,0)),
                 "gated":gated,"end_to_end_test_s":te_wall,
                 "train_wall_s":wall,"train_cpu_s":cpu,
                 "peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
            result["models"].append(rec)
            if a.weights_dir:
                atomic_npz(a.weights_dir/f"words-{int(role)}-{seed}.npz",
                           {"A":w[0],"B":w[1],"bias":w[2],"threshold":np.array(cutoff),
                            "meta":json.dumps({"schema":1,"role":role,"seed":seed,"labels":LABELS})})
            print(role,seed,cutoff,rec["ungated"]["exact"],rec["gated"]["exact"],
                  rec["gated"]["returned"],rec["gated"]["unsupported_returned"],flush=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()

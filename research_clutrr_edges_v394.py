"""Audit human-derived CLUTRR template wording against two-edge annotations."""
import argparse,ast,csv,hashlib,json,re
from collections import Counter
from pathlib import Path
SHAS={"train":"38963d01a20789acdd38bc4a338f59070457928072f018657c9cb59e6d7447de","test":"d49c7cbe4f575b48b279313e706ef43e127bfa85b0e860db94fdeb617aea07e9"}
KIN="father mother son daughter brother sister husband wife grandson granddaughter grandfather grandmother".split()
ALT="|".join(sorted(KIN,key=len,reverse=True))
PATTERNS=[
(re.compile(r"\[([^\]]+)\] is (?:the )?("+ALT+r") of \[([^\]]+)\]",re.I),lambda a,r,b:(b,r.lower(),a)),
(re.compile(r"\[([^\]]+)\]'s ("+ALT+r") (?:is )?\[([^\]]+)\]",re.I),lambda a,r,b:(a,r.lower(),b)),
(re.compile(r"\[([^\]]+)\] is \[([^\]]+)\]'s ("+ALT+r")\b",re.I),lambda a,b,r:(b,r.lower(),a)),
]
INVERSE={"father":("son","daughter"),"mother":("son","daughter"),"son":("father","mother"),"daughter":("father","mother"),
         "brother":("brother","sister"),"sister":("brother","sister"),"husband":("wife","wife"),"wife":("husband","husband"),
         "grandfather":("grandson","granddaughter"),"grandmother":("grandson","granddaughter"),"grandson":("grandfather","grandmother"),"granddaughter":("grandfather","grandmother")}
def mask(s):
    seen={}
    def replace(m):
        k=m[1].casefold()
        if k not in seen:seen[k]=len(seen)
        return f"person{seen[k]}"
    return " ".join(re.findall(r"[a-z0-9']+",re.sub(r"\[([^\]]+)\]",replace,s).lower()))

def edges(story,genders):
    out=set()
    for rx,orient in PATTERNS:
        for m in rx.finditer(story):
            a,r,b=orient(*m.groups());out.add((a,r,b))
            if genders.get(a) in {"male","female"}:
                out.add((b,INVERSE[r][int(genders[a]=="female")],a))
    return out
def proof(r):
    q=ast.literal_eval(r["query"])
    steps=ast.literal_eval(r["proof_state"])
    if len(steps)!=1 or len(steps[0])!=1:return None
    ((a,rel,b),link),=steps[0].items()
    if (a,b)!=q or rel!=r["target_text"] or len(link)!=2:return None
    if not (link[0][0]==a and link[1][2]==b and link[0][2]==link[1][0]):return None
    return tuple(link)
def scope(train,test):
    train_masks={mask(r["story"]) for r in train if r["task_name"]=="task_1.2"}
    done=set();c=Counter();fams=set()
    for r in test:
        if r["task_name"]!="task_1.2":continue
        c["test_depth2"]+=1
        root=mask(r["story"])
        if root in train_masks:c["train_mask_collision"]+=1;continue
        if root in done:c["test_mask_collision"]+=1;continue
        done.add(root)
        e=proof(r)
        if e is None:continue
        c["proved_depth2"]+=1
        gender=dict(x.split(":",1) for x in r["genders"].split(","))
        exact=edges(r["story"],gender)
        exact_hits=sum(k in exact for k in e)
        bag=re.findall(r"\b(?:"+ALT+r")\b",r["story"].lower())
        # Give the lexical baseline the correct roles, testing only presence, not endpoint attribution.
        known=all(k[1] in bag for k in e)
        c["lexical_role_pair_present"]+=known
        c["exact_at_least_one_edge"]+=exact_hits>=1
        c["exact_both_ordered_edges"]+=exact_hits==2
        if exact_hits==2:fams.add(tuple(k[1] for k in e))
    return {"counts":c,"supported_relation_pairs":len(fams),
            "route":"candidate_review" if c["exact_both_ordered_edges"]>=16 and len(fams)>=4 else "insufficient"}
def read(split,p):
    b=Path(p).read_bytes()
    if hashlib.sha256(b).hexdigest()!=SHAS[split]:raise ValueError("wrong source")
    return list(csv.DictReader(b.decode("utf-8").splitlines()))
def main():
    p=argparse.ArgumentParser()
    for x in ("out","train","test"):p.add_argument("--"+x,required=True)
    p.add_argument("--threads",type=int,choices=[1],default=1);p.add_argument("--receipt");a=p.parse_args()
    if a.receipt:
        r=json.loads(Path(a.receipt).read_text())
        x={"route":"no_fit","counts":r["counts"],"next":"Find annotations at the level of original full authoring roots, rather than recycled clauses."}
    else:x=scope(read("train",a.train),read("test",a.test))
    with open(a.out,"x",encoding="utf-8") as f:json.dump(x,f,indent=2,sort_keys=True)
if __name__=="__main__":main()

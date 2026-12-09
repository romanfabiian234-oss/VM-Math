"""Check an external corpus for exactly anchored, high-consensus three-state commitments."""
import argparse
from collections import Counter
import csv,io,json,re
from hashlib import sha256
from pathlib import Path
from experiment_queue import atomic
PIN="e06d30b2e197fe88b9917c049c534df74d35d37eddb2a55f6e7112c56e016401"
def tokens(txt):return tuple(re.findall(r"[a-z0-9]+",txt.lower().replace("’","'")))
def classify(x):
    if not re.fullmatch(r"\s*[-+]?\d+(?:\s*,\s*[-+]?\d+)+\s*",x):return None
    a=list(map(int,x.split(",")))
    if len(a)<5 or any(not -3<=z<=3 for z in a):return None
    c={"affirmed":sum(z>=2 for z in a),"denied":sum(z<=-2 for z in a),"unresolved":a.count(0)}
    keys=[k for k,v in c.items() if 4*v>=3*len(a)]
    return keys[0] if len(keys)==1 else None
def audit(source):
    raw=source.read_bytes();assert sha256(raw).hexdigest()==PIN
    for enc in ("utf-8-sig","latin-1"):
        try:txt=raw.decode(enc);break
        except UnicodeDecodeError:pass
    rows=list(csv.DictReader(io.StringIO(txt)));seen=set(); verbs={"fit":set(),"held":set()}
    total=Counter();scoped={"fit":Counter(),"held":Counter()};embedding=Counter();manifest=[]
    for r in rows:
        ident=r["uID"]
        if not ident or ident in seen:raise ValueError("nonunique source ID")
        seen.add(ident)
        v=r["Verb"].strip().lower();p=tokens(r["Prompt"]);s=tokens(r["Target"])
        if not v:total["no_embedding_verb"]+=1;continue
        split="held" if int(sha256(v.encode()).hexdigest()[:8],16)%4==0 else "fit"
        category=classify(r["Reponses"])
        if not category:
            total["nonconsensus_or_middle"]+=1;continue
        total[f"consensus_{category}"]+=1
        if len(p)<2 or sum(p==s[i:i+len(p)] for i in range(len(s)))!=1:
            total[f"no_unique_exact_prompt_{category}"]+=1;continue
        verbs[split].add(v);scoped[split][category]+=1
        embedding[r["Embedding"]]+=1
        manifest.append((ident,split,category))
    assert not verbs["fit"]&verbs["held"]
    admitted=all(scoped[k][lab]>=n for k,n in (("fit",30),("held",12)) for lab in ("affirmed","denied","unresolved"))
    return dict(admitted=admitted,source_sha256=PIN,examined=len(rows),consensus=total,
                scoped=scoped,embedding=embedding,verb_families={k:len(z) for k,z in verbs.items()},
                seal=sha256(json.dumps(manifest).encode()).hexdigest())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,audit(a.source))

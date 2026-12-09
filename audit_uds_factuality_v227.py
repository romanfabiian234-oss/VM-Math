"""Join authored high-confidence factuality labels to exact pinned text."""
import argparse
from collections import Counter,defaultdict
import csv,io,json,re,tarfile
from hashlib import sha256
from pathlib import Path
from experiment_queue import atomic
PIN={"archive":"69513077b9d0beeefb8e8e191ead492bfd658282d10c267d26f95f034a11f92a",
     "train":"4199e447ec4902a26b3b1550375e359a3f9908fcb0bebe02ae2bc37997a9d3ab",
     "dev":"679dcc500e4a8a5cf13853928d5185580d087d4266a96069a1ee89c6116cfa27",
     "test":"369f2b77ce7f625251aeedd7e362e1aa503f14b956fa5ece9cb1b51036394919"}
MEMBER="it-happened/it-happened_eng_ud1.2_07092017.tsv"
TRANSFER={"give","send","receive","deliver","hand","pass","transfer","supply","donate","accept","obtain","acquire","provide","contribute","return","lend","borrow"}
def pinned(p,sha):
    raw=p.read_bytes()
    if sha256(raw).hexdigest()!=sha:raise ValueError("source checksum mismatch")
    return raw
def conll(raw):
    res=[]
    for block in re.split(r"\n\s*\n",raw.decode().strip()):
        data=[x.split("\t") for x in block.splitlines() if x and not x.startswith("#")]
        t={int(row[0]):(row[1],row[2],row[3]) for row in data if row[0].isdigit()}
        if t:res.append(t)
    return res
def sig(raw):
    return " ".join(re.findall(r"[a-z]+|#",re.sub(r"\d+","#"," ".join(raw).lower())))
def build(a,*,include=False):
    bio=io.BytesIO(pinned(a.archive,PIN["archive"]))
    with tarfile.open(fileobj=bio,mode="r:gz") as tf:
        f=tf.extractfile(MEMBER)
        assert f is not None
        labels=list(csv.DictReader(io.TextIOWrapper(f,encoding="utf-8"),delimiter="\t"))
    doc={k:conll(pinned(getattr(a,k),PIN[k])) for k in ("train","dev","test")}
    assert {k:len(v) for k,v in doc.items()}=={"train":12543,"dev":2002,"test":2077}
    c=Counter();groups=defaultdict(dict); conflicts=set();active_map={}
    for row in labels:
        k=row["Split"]; f,n=row["Sentence.ID"].split()
        if f!=f"en-ud-{k}.conllu":raise ValueError("split filename mismatch")
        n,j=int(n),int(row["Pred.Token"])
        tokens=doc[k][n-1] if 0<n<=len(doc[k]) else {}
        lemma=row["Pred.Lemma"].casefold();item=tokens.get(j)
        if item is None or item[1].casefold()!=lemma:
            c[f"{k}_lemma_mismatch"]+=1;continue
        c[f"{k}_lemma_match"]+=1
        if any(row[z]!="True" for z in ("Is.Predicate","Is.Understandable","Keep")):continue
        if row["Happened"] not in ("true","false") or row["Confidence"] not in ("3","4"):continue
        key=(k,n,j,lemma);worker=row["Annotator.ID"]
        flag=int(row["Happened"]=="true")
        if worker in groups[key] and groups[key][worker]!=flag:conflicts.add(key)
        groups[key][worker]=flag
    clean={k:[tuple(t[z][0] for z in sorted(t)) for t in d] for k,d in doc.items()}
    excluded={sig(t) for t in clean["train"]+clean["dev"]}
    out={};rows={}
    for k in ("train","dev","test"):
        m=Counter();raw=[]
        inventory=[]
        for key,g in sorted(groups.items()):
            split,n,j,lemma=key
            if split!=k or key in conflicts or len(g)<2 or len(set(g.values()))!=1:continue
            toks=clean[split][n-1]
            if split=="test" and sig(toks) in excluded:
                m["prior_masked_context"]+=1;continue
            target=list(sorted(doc[split][n-1])).index(j)
            assert toks[target]==doc[split][n-1][j][0]
            val=next(iter(g.values()));tag="positive" if val else "negative"
            m[tag]+=1
            if lemma in TRANSFER:
                m["transfer_"+tag]+=1
                if any(re.search(r"\d",x) for x in toks):m["numeric_transfer_"+tag]+=1
            inventory.append((n,j,lemma,val));raw.append((n,toks,target,lemma,val))
        rows[k]=raw
        out[k]={"counts":m,"seal":sha256(json.dumps(inventory).encode()).hexdigest()}
    f,h=out["train"]["counts"],out["test"]["counts"]
    receipt=dict(broad_admitted=min(f["positive"],f["negative"])>=100 and min(h["positive"],h["negative"])>=40,
                 transfer_admitted=h["transfer_positive"]>=40 and h["transfer_negative"]>=15,
                 source_sha256=PIN,alignment=c,splits=out)
    return (receipt,rows) if include else receipt
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("archive","train","dev","test","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,build(a))

"""Screen a pinned public NumGLUE Dev slice; no training or raw example export."""
from pathlib import Path
import argparse, json, hashlib, re
from collections import Counter
from fractions import Fraction as F

DIG=r'(?:\d+\.\d+|\d+)'
LENGTH={"mm":F(1,1000),"cm":F(1,100),"m":F(1),"meter":F(1),"meters":F(1),
        "inch":F(127,5000),"inches":F(127,5000),"feet":F(381,1250),
        "foot":F(381,1250),"yards":F(1143,1250),"yard":F(1143,1250)}
UNIT="|".join(sorted(LENGTH, key=len, reverse=True))
PAIR=rf"({DIG})\s*({UNIT})\b"
DIG_RX=re.compile(DIG)
def prediction(m1, m2, direction):
    a,u=m1; b,v=m2
    x,y=F(a)*LENGTH[u], F(b)*LENGTH[v]
    raw_x,raw_y=F(a),F(b)
    def order(s,t):
        return None if s==t else ("option 1" if ((s<t)==(direction=="min")) else "option 2")
    return order(x,y),order(raw_x,raw_y),u!=v

def witness(row):
    q,o1,o2=(row[k].strip().lower() for k in ("question","Option1","Option2"))
    if q=="which do you think would be easier to hear?":
        m=[re.fullmatch(rf"a helicopter that is flying {PAIR} away\.?",o) for o in (o1,o2)]
        if all(m): return "aircraft_acoustic_distance",m[0].groups(),m[1].groups(),"min"
    if q.startswith("as the police siren moves from a distance of ") and (o1,o2)==("louder","quieter"):
        m=re.fullmatch(rf"as the police siren moves from a distance of {PAIR} from my house to {PAIR} from my house, it became\?",q)
        if m:
            a,u,b,v=m.groups()
            return "same_siren_distance",(b,v),(a,u),"min"
    if q.startswith("sue wrapped saran wrap") and (o1,o2)==("the saran wrap is thinner","the toilet lid is thinner"):
        m1=re.search(rf"saran wrap which is {PAIR} thick",q)
        m2=re.search(rf"toilet lid which is {PAIR} thick",q)
        if m1 and m2: return "direct_thickness",m1.groups(),m2.groups(),"min"
    return None

def screen(source):
    blob=Path(source).read_bytes()
    sha=hashlib.sha256(blob).hexdigest()
    if sha!="8ead554c0533992f3af782120d8b35030d8a29d136a0565d50db0866010d16c8": raise ValueError("unexpected source hash")
    counts=Counter(); suites={}
    for line in blob.splitlines():
        row=json.loads(line)
        counts[row["type"]]+=1
        if row["type"]!="Type_3": continue
        picked=witness(row)
        if picked is None: continue
        root,a,b,d=picked
        p,raw,mixed=prediction(a,b,d)
        label=row["answer"].lower()
        mode="mixed" if mixed else "same"
        slot=suites.setdefault(root,{}).setdefault(mode,Counter())
        slot.update({"scored":1,"unit_exact":int(p==label),"raw_magnitude":int(raw==label),
                     "always_option_1":int(label=="option 1"),"ambiguous_equal":int(p is None),
                     "unit_flips_prediction":int(p!=raw)})
    # Related numeric variants count once, never as independent roots.
    root_counts={mode:sum(mode in v for v in suites.values()) for mode in ("mixed","same")}
    result={"counts":counts,"families":suites,"root_counts":root_counts,"source_sha256":sha}
    result["route"]="independent_review" if min(root_counts.values())>=8 else "source_shortfall"
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--receipt")
    p.add_argument("--threads", type=int, default=1, choices=[1])
    a=p.parse_args()
    if a.receipt:
        previous=json.loads(Path(a.receipt).read_text())
        if previous["route"]!="source_shortfall": raise ValueError("wrong route")
        result={"route":"no_fit","root_counts":previous["root_counts"],
                "next":"use more distinct source roots; do not split numeric variants across training and evaluation"}
    else:
        result=screen(a.source)
    with open(a.out,"x",encoding="utf-8") as f: json.dump(result,f,indent=2,sort_keys=True)
if __name__=="__main__": main()

"""V374: verify a private semantic review and gate follow-on work."""
from fractions import Fraction
from pathlib import Path
import argparse,collections,hashlib,json,os
ap=argparse.ArgumentParser()
ap.add_argument("--review",type=Path,required=True);ap.add_argument("--manifest",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
ap.add_argument("--mode",choices=("certify","diagnose"),required=True);ap.add_argument("--receipt",type=Path)
ap.add_argument("--threads",type=int,required=True)
a=ap.parse_args();assert a.threads==1
m=json.loads(a.manifest.read_text())
sig=hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()
assert sig=="1c64d66fe231f8640c1c7296f52837296d6cb16f925d19a91fa42a98d5440060"
r=json.loads(a.review.read_text())
assert set(r)==set(m) and all(len(r[k])==len(m[k])==12 for k in m)
stats={}
fn={"gt":lambda x,y:x>y,"ge":lambda x,y:x>=y,"lt":lambda x,y:x<y}
for fam,rec in r.items():
 c=collections.Counter()
 for x in rec:
  d=x["disposition"]
  if d!="directly_supported":
   assert d in {"ambiguous_or_approximate","wrong_operation","label_inconsistent"} and x.get("type")
   c[d]+=1;continue
  assert x["unit"] and x["type"]
  vals=list(map(Fraction,x["values"]))
  if fam=="difference":
   assert len(vals)==2
   y=vals[0]-vals[1]
  else:
   assert len(vals)>=2
   y=sum(fn[x["relation"]](n,Fraction(x["threshold"])) for n in vals)
  assert y==Fraction(x["gold"])
  c[d]+=1
 stats[fam]=dict(c)
min_per_family=10
admitted=all(v.get("directly_supported",0)>=min_per_family for v in stats.values())
out={"source_manifest_sha256":sig,"counts":stats,"minimum_each":min_per_family,"route":"candidate_expand" if admitted else "scope_diagnosis"}
if a.mode=="diagnose":
 parent=json.loads(a.receipt.read_text())
 assert parent==out and not admitted
 out["next"]="normalize_units_and_operator_before_fit"
 out["shortfall"]={k:max(0,min_per_family-v.get("directly_supported",0)) for k,v in stats.items()}
t=a.out.with_suffix(".tmp");t.write_text(json.dumps(out,indent=2));os.replace(t,a.out)
print(json.dumps(out),flush=True)

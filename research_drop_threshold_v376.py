"""V376/V377: boundary-sensitive test candidates from an unreused DROP fold."""
import argparse,collections,hashlib,json,os,re,zipfile
from pathlib import Path
a=argparse.ArgumentParser()
a.add_argument("--source",type=Path,required=True);a.add_argument("--state",type=Path,required=True)
a.add_argument("--stage",choices=("screen","check","shortfall"),required=True)
a.add_argument("--out",type=Path,required=True);a.add_argument("--threads",type=int,required=True)
x=a.parse_args();assert x.threads==1
RAW="39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
assert hashlib.sha256(x.source.read_bytes()).hexdigest()==RAW
with zipfile.ZipFile(x.source) as z:
 train,dev=(json.loads(z.read(f"drop_dataset/drop_dataset_{s}.json")) for s in ("train","dev"))
def sig(s):return hashlib.sha256(" ".join(re.findall(r"[a-z0-9]+",s.lower())).encode()).hexdigest()
dev_set={sig(p["passage"]) for p in dev.values()}
private=json.loads((x.state/"v373-private-witness-manifest.json").read_text())
excluded={h for rows in private.values() for h,_ in rows}
qrx=re.compile(r"^how many field goals(?: of)?\s+(over|more than|above|at least|at most|less than|under)\s+(\d{1,2})\s*[- ]?yards?\b(?: were (?:made|kicked|scored|hit))?\??$",re.I)
vrx=re.compile(r"(?<!\d)(\d{1,2})(?:-yard| yards?)\s+field goal\b",re.I)
grx=re.compile(r"\bfield goals?\b",re.I)
badqual=re.compile(r"\b(?:miss(?:ed|es)?|blocked|attempt(?:ed|s)?)\b.{0,28}\bfield goal|\bfield goal\b.{0,23}\b(?:miss(?:ed|es)?|blocked|attempt(?:ed|s)?)\b",re.I)
OP={"over":"gt","more than":"gt","above":"gt","at least":"ge","at most":"le","less than":"lt","under":"lt"}
def norm_answer(p):return p.replace(",","").strip()
def count(v,t,op):
 return sum({"gt":n>t,"ge":n>=t,"lt":n<t,"le":n<=t}[op] for n in v)
c=collections.Counter();seen=set();rows=[]
for d in train.values():
 p=d["passage"];h=sig(p)
 if h in seen or h in dev_set or h in excluded or int(h[:4],16)%5 != 1:continue
 seen.add(h)
 for q in d["qa_pairs"]:
  query=q["question"].strip();m=qrx.fullmatch(query)
  if not m:continue
  c["narrow_questions"]+=1
  hit=list(vrx.finditer(p));allm=list(grx.finditer(p))
  if len(hit)!=len(allm) or len(hit)<2 or badqual.search(p):
   c["incomplete_or_contested_inventory"]+=1;continue
  op=OP[m[1].lower()]; t=int(m[2]);v=[int(f[1]) for f in hit]
  gold=norm_answer(q["answer"]["number"])
  if not gold.isdecimal() or int(gold)!=count(v,t,op):
   c["source_answer_disagrees"]+=1;continue
  if sum(n==t for n in v)!=0:c["published_threshold_discriminates"]+=1
  # Construct new exact strict/inclusive contrast at an actual measured interior value.
  options=sorted({i for i in v if sum(n>i for n in v)>0 and sum(n<i for n in v)>0})
  if not options:continue
  fresh=options[len(options)//2]
  if any(y[0]==h for y in rows):continue
  rows.append((h,sig(query),v,fresh))
dataset_sha=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
out={"candidate_roots":len(rows),"counts":dict(c),"panel_sha256":dataset_sha,"route":"boundary_check" if len(rows)>=8 else "source_shortfall","not_historical_independence":True}
if x.stage!="screen":
 p=json.loads((x.state/"v376.json").read_text())
 assert out==p
 if x.stage=="check":
  assert out["route"]=="boundary_check"
  pairs=[(count(v,t,"gt"),count(v,t,"ge")) for _,_,v,t in rows]
  assert all(inc-exc==sum(n==t for n in v) and inc>exc for (_,_,v,t),(exc,inc) in zip(rows,pairs))
  out.update(exact_paired_certificates=len(pairs),always_inclusive_answers_correct=len(pairs),always_inclusive_full_pairs_correct=0,next="manual_inventory_review")
 else:
  assert out["route"]=="source_shortfall"
  out.update(shortfall=8-len(rows),next="collect_fresh_source_questions")
t=x.out.with_suffix(".tmp");t.write_text(json.dumps(out,indent=2));os.replace(t,x.out)
print(json.dumps(out),flush=True)

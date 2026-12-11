"""Fixed, narrow field-goal extraction contrast on a new DROP passage fold."""
import argparse,collections,hashlib,json,os,re,zipfile
from pathlib import Path
a=argparse.ArgumentParser();a.add_argument("--source",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--threads",type=int,required=True);a.add_argument("--stage",choices=("screen","audit","classify"),required=True);a.add_argument("--receipt",type=Path)
x=a.parse_args();assert x.threads==1
SHA="39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
assert hashlib.sha256(x.source.read_bytes()).hexdigest()==SHA
vrx=re.compile(r"(?<!\d)(\d{1,2})(?:-yard| yards?)\s+field goal\b",re.I)
grx=re.compile(r"(?<!\d)(\d{1,2})\s+and\s+(?:a\s+)?(\d{1,2})-yard\s+field goal\b",re.I)
mr=re.compile(r"\bfield goals?\b",re.I)
negative=re.compile(r"\b(?:miss(?:ed|es|ing)?|blocked|failed|attempt(?:ed|ing)?)\b",re.I)
positive=re.compile(r"\b(?:made|mak(?:ing|es)|kicked|kicking|nailed|nailing|hit|hitting|booted|booting|scored|scoring|got|getting|completed|completing|converted|converting)\b",re.I)
qrx=re.compile(r"^how many field goals(?: of)?\s+(over|more than|above|at least|at most|less than|under)\s+(\d{1,2})\s*[- ]?yards?\b(?: were (?:made|kicked|scored|hit))?\??$",re.I)
def inv(p,grouped):
 hits=list(vrx.finditer(p)); mentions=list(mr.finditer(p))
 if not hits or len(hits)!=len(mentions):return None
 groups={m.end():m for m in grx.finditer(p)}
 if not grouped:
  # Match V376's single-tail rule and conservative exclusion policy.
  if re.search(r"\b(?:miss(?:ed|es)?|blocked|attempt(?:ed|s)?)\b.{0,28}\bfield goal|\bfield goal\b.{0,23}\b(?:miss(?:ed|es)?|blocked|attempt(?:ed|s)?)\b",p,re.I):return None
  return [int(m[1]) for m in hits]
 out=[]; end=-1
 for m in hits:
  g=groups.get(m.end());start=g.start() if g else m.start()
  lead=p[max(end+1,start-50):start];tail=p[m.end():m.end()+25]
  # A clause with a possibly unsuccessful attempt is not silently averaged in
  # with successful goals. Prefer abstention when scope is unclear.
  if negative.search(lead.split(".")[-1].split(";")[-1]) or re.match(r"\s+(?:was|got|is)\s+(?:blocked|missed|unsuccessful)",tail,re.I):return None
  if g and not positive.search(lead.split(".")[-1].split(";")[-1]):return None
  if g:out.append(int(g[1]))
  out.append(int(m[1]));end=m.end()-1
 return out
def count(v,t,op):
 return sum({"over":n>t,"more than":n>t,"above":n>t,"at least":n>=t,"at most":n<=t,"less than":n<t,"under":n<t}[op] for n in v)
def sign(t):return hashlib.sha256(" ".join(re.findall(r"[a-z0-9]+",t.lower())).encode()).hexdigest()
test=[
 ("The kicker made a 23 and a 39-yard field goal.",[23,39]),
 ("The kicker missed a 23 and a 39-yard field goal.",None),
 ("The team cited a 23 and a 39-yard field goal.",None),
 ("The kicker made a 39-yard field goal and later a 42-yard field goal.",[39,42]),
 ("The kicker attempted a 41-yard field goal.",None),
 ("A 40-yard field goal was blocked.",None),
 ("A kicker nailed a 41-yard field goal and then hit a 50 and a 54-yard field goal.",[41,50,54]),
 ("The team made field goals from 28 yards and 36 yards.",None),
]
assert all(inv(p,True)==v for p,v in test)
with zipfile.ZipFile(x.source) as z:
 t,d=(json.loads(z.read(f"drop_dataset/drop_dataset_{f}.json")) for f in ("train","dev"))
dev={sign(r["passage"]) for r in d.values()};seen=set();c=collections.Counter();root=set();detail=[]
for p in t.values():
 txt=p["passage"];h=sign(txt)
 if h in seen or h in dev or int(h[:4],16)%5!=2:continue
 seen.add(h)
 for row in p["qa_pairs"]:
  m=qrx.fullmatch(row["question"].strip()); y=row["answer"]["number"].strip()
  if not m or not y.isdecimal():continue
  c["eligible_questions"]+=1; op=m[1].lower(); threshold=int(m[2]); y=int(y)
  a0,a1=inv(txt,False),inv(txt,True)
  c["old_answered"]+=a0 is not None;c["new_answered"]+=a1 is not None
  old=None if a0 is None else count(a0,threshold,op)
  new=None if a1 is None else count(a1,threshold,op)
  c["old_agrees"]+=old==y;c["new_agrees"]+=new==y
  if old is not None and new is not None:
   c["both_answered"]+=1
   c["fixes"]+=old!=y and new==y;c["regressions"]+=old==y and new!=y
   if old!=new: root.add(h);detail.append((h,sign(row["question"]),old==y,new==y))
result={"counts":dict(c),"distinct_changed_roots":len(root),"tests":len(test),"route":"review_changes" if root else "no_material_changes","data_scope":"new passage hash fold; author answers only, not full text validation"}
if x.stage!="screen":
 assert x.receipt and json.loads(x.receipt.read_text())==result
 if x.stage=="audit":
  assert result["route"]=="review_changes"
  result["next"]="audit_grounding_and_not_just_numeric_agreement"
  result["private_case_fingerprint"]=hashlib.sha256(json.dumps(sorted(detail)).encode()).hexdigest()
 else:
  assert result["route"]=="no_material_changes"
  result["next"]="new_source_or_semantically_different_family"
tmp=x.out.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2));os.replace(tmp,x.out)
print(json.dumps(result),flush=True)


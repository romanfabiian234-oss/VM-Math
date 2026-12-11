"""V368: bounded exact-difference source screening on pinned AllenAI DROP."""
import hashlib,json,re,zipfile,collections as C,itertools as I, time
from pathlib import Path
want="39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
p=Path("drop-v368.zip");assert hashlib.sha256(p.read_bytes()).hexdigest()==want
now=time.monotonic()
z=zipfile.ZipFile(p)
f=lambda label:json.loads(z.read(f"drop_dataset/drop_dataset_{label}.json"))
dev,train=f("dev"),f("train")
norm=lambda s:" ".join(re.findall(r"[a-z0-9]+",s.lower()))
trainp={hashlib.sha256(norm(x["passage"]).encode()).digest() for x in train.values()}
pattern=re.compile(r"^how many\b.{1,100}\b(more|fewer|less)\b.{1,160}\bthan\b",re.I)
numbers=re.compile(r"(?<![\w.])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?![\w.]|,[0-9])")
tot=C.Counter(); roots=set(); by=C.defaultdict(set)
for pid,obj in sorted(dev.items()):
 text=obj["passage"]; ph=hashlib.sha256(norm(text).encode()).digest()
 if ph in trainp:tot["train_text_overlap_passages"]+=1;continue
 ns=[(m.start(),int(m.group().replace(",",""))) for m in numbers.finditer(text)]
 # Restrict the expression space: unique source mentions of 0..999 only, exactly two.
 if not 2<=len(ns)<=48:continue
 for row in obj["qa_pairs"]:
  m=pattern.search(row["question"])
  if not m:continue
  tot["explicit_difference_questions"]+=1
  ans=row["answer"].get("number","").strip().replace(",","")
  if not ans.isdecimal() or not 1<=int(ans)<=999:continue
  gold=int(ans); checked=row.get("validated_answers",[])
  cv=[q.get("number","").strip().replace(",","") for q in checked]
  if not cv or any(not x.isdecimal() or int(x)!=gold for x in cv):continue
  tot["consensus_positive_integer"]+=1
  placements=[(u,v) for u,v in I.combinations(ns,2) if max(u[1],v[1])<=999 and abs(u[1]-v[1])==gold]
  if not placements:continue
  tot["at_least_one_pair"]+=1
  if len(placements)!=1:continue
  tot["one_literal_pair"]+=1
  if not re.search(r"[!?]",row["question"]):continue
  roots.add(ph)
  by[ph].add(gold)
out={"source_sha256":want,"train_passages":len(train),"dev_passages":len(dev),"counts":dict(tot),"candidate_roots":len(roots),"same_passage_distinct_answers":sum(len(v)>=2 for v in by.values()),"elapsed_seconds":round(time.monotonic()-now,4),"admission":"arithmetic certificate and annotator agreement only; direct semantic source binding requires review"}
a=Path("v368-audit.tmp");a.write_text(json.dumps(out,indent=2));a.replace("v368-audit.json");print(json.dumps(out))

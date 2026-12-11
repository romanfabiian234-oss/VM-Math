"""V382: conservative source screen for chronological event binding, no reuse of V380 fold."""
import argparse,collections,hashlib,json,os,re,zipfile
from pathlib import Path
a=argparse.ArgumentParser();a.add_argument("--source",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--threads",type=int,required=True);a.add_argument("--stage",choices=("screen","gate"),required=True);a.add_argument("--receipt",type=Path)
x=a.parse_args();assert x.threads==1
assert hashlib.sha256(x.source.read_bytes()).hexdigest()=="39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
def h(s):return hashlib.sha256(" ".join(re.findall(r"[a-z0-9]+",s.lower())).encode()).hexdigest()
with zipfile.ZipFile(x.source) as z:
 train,dev=(json.loads(z.read(f"drop_dataset/drop_dataset_{f}.json")) for f in ("train","dev"))
devhash={h(o["passage"]) for o in dev.values()}
qpat=re.compile(r"^how many (?:yards?|yards? long) (?:was|were) the (first|last) (field goal|(?:touchdown|td) pass|(?:touchdown|td) run)(?: of the game)?\??$",re.I)
dpat=re.compile(r"^how many (?:more|fewer|less) yards? (?:was|were) the (first|last) (field goal|(?:touchdown|td) pass|(?:touchdown|td) run) than the (first|last)(?: (?:field goal|(?:touchdown|td) pass|(?:touchdown|td) run))?\??$",re.I)
def key(s):return s.lower().replace("td ","touchdown ")
event=re.compile(r"\b(?:field goal|(?:touchdown|td) pass|(?:touchdown|td) run)s?\b",re.I)
nr=re.compile(r"(?<!\d)(\d{1,2})-yard\s+(?:field goal|(?:touchdown|td) pass|(?:touchdown|td) run)\b",re.I)
unsafe=re.compile(r"\b(?:missed|attempted|blocked|overturned|nullified|called back)\b",re.I)
c=collections.Counter();seen=set();rows=[];roots=collections.defaultdict(set)
for o in train.values():
 p=o["passage"];root=h(p)
 if root in seen or root in devhash or int(root[:4],16)%5!=3:continue
 seen.add(root); ev=list(event.finditer(p));numbers=list(nr.finditer(p))
 for row in o["qa_pairs"]:
  q=row["question"].strip();sq=qpat.fullmatch(q);sd=dpat.fullmatch(q)
  if not (sq or sd):continue
  c['matched_questions']+=1
  qkind=key((sq or sd)[2]);v=row["answer"].get("number","").strip()
  if not v.isdecimal():continue
  values=[int(m[1]) for m in numbers if key(m.group().split('-yard ',1)[1])==qkind] if all('-yard ' in m.group() for m in numbers) else []
  qty=sum(key(m.group())==qkind for m in ev)
  if qty!=len(values) or len(values)<2:
   c['incomplete_surface_inventory']+=1;continue
  if unsafe.search(p):c['ambiguous_scoring']+=1;continue
  if values[0]==values[-1]:c['no_first_last_contrast']+=1;continue
  target=values[0 if (sq or sd)[1].lower()=='first' else -1]
  if sd:
   if sd[1].lower()==sd[3].lower():continue
   target=abs(values[0]-values[-1])
  if target!=int(v):c['source_answer_disagreement']+=1;continue
  family="retrieve_endpoint" if sq else "compare_endpoints"
  roots[family].add(root);rows.append((family,root,h(q)))
census={k:len(roots[k]) for k in ['retrieve_endpoint','compare_endpoints']}
result=dict(counts=dict(c),family_roots=census,route="manual_review" if min(census.values())>=8 else "source_shortfall",scope="bounded candidates only; first/last positional grounding, not arithmetic model quality")
if x.stage=='gate':
 assert x.receipt and json.loads(x.receipt.read_text())==result
 result['next']='text_witness_audit' if result['route']=='manual_review' else 'sample_a_different_semantic_family_or_source'
if rows:result_digest=hashlib.sha256(json.dumps(sorted(set(rows))).encode()).hexdigest()
else:result_digest=None
if x.stage=='gate':result['candidate_fingerprint']=result_digest
t=x.out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2));os.replace(t,x.out);print(json.dumps(result),flush=True)


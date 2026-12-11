"""DROP routing admission: discovery excludes prior DEV and held annotation fold."""
import argparse,collections,hashlib,itertools,json,os,re,zipfile
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument("--mode",choices=("screen","sample","diagnose"),required=True)
ap.add_argument("--source",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
ap.add_argument("--screen",type=Path);ap.add_argument("--threads",type=int,required=True)
a=ap.parse_args();assert a.threads==1
RAW="39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6"
assert hashlib.sha256(a.source.read_bytes()).hexdigest()==RAW
with zipfile.ZipFile(a.source) as z:
 train=json.loads(z.read("drop_dataset/drop_dataset_train.json"))
 dev=json.loads(z.read("drop_dataset/drop_dataset_dev.json"))
digit=re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\w.]|,\d)")
direct=re.compile(r"^how many\s+(more|fewer|less)\s+([a-z-]{2,})\b.{1,150}\bthan\b",re.I)
count=re.compile(r"^how many\s+([a-z-]{2,})\b.{1,65}\b(?:at least|at most|less than|more than|over|under)\s+\d+\b",re.I)
UNITS={"yards","points","votes","people","workers","residents","runs","goals","teams","students","children","men","women","games","wins","losses","votes","years","days","members","candidates","deaths","percent","percentage","millions"}
def sig(s):return hashlib.sha256(" ".join(re.findall(r"[a-z0-9]+",s.lower())).encode()).hexdigest()
devsig={sig(p['passage']) for p in dev.values()}
stats=collections.Counter();rootset=collections.defaultdict(set);rows=[];seen=set()
for obj in train.values():
 p=obj['passage'];h=sig(p)
 if h in seen or h in devsig:continue
 seen.add(h)
 if int(h[:4],16)%5!=0:continue # silo: do not sample model-fit status from another split
 pos=[(m.start(),int(m.group().replace(',',''))) for m in digit.finditer(p)]
 if not 2<=len(pos)<=48:continue
 for row in obj['qa_pairs']:
  q=row['question'];qt=sig(q);val=row['answer'].get('number','').strip().replace(',','')
  if not val.isdecimal() or not 1<=int(val)<=999:continue
  gold=int(val);d,c=direct.search(q),count.search(q)
  if d and d[2].lower() in UNITS and not c:
   choices=[(x[0],y[0]) for x,y in itertools.combinations(pos,2) if max(x[1],y[1])<=999 and abs(x[1]-y[1])==gold]
   stats["direct"]+=1
   if len(choices)==1:
    stats["direct_single_witness"]+=1;rootset["difference"].add(h);rows.append(("difference",h,qt))
  elif c and not d and c[1].lower() not in {"more","less","fewer"}:
   stats["threshold_count"]+=1;rootset["threshold_count"].add(h);rows.append(("threshold_count",h,qt))
  elif c or d:stats["excluded_competing_or_unknown"]+=1
counts={k:len(rootset[k]) for k in ("difference","threshold_count")}
result={"source_sha256":RAW,"counts":dict(stats),"roots_by_candidate_family":counts,
 "route":"audit_sample" if min(counts.values())>=12 else "audit_yield",
 "scope":"lexical provisional source admission; no proof of semantics or independence from all historical training; never a score"}
if a.mode!="screen":
 prior=json.loads(a.screen.read_text());assert prior["route"]==result["route"] and prior["roots_by_candidate_family"]==counts
 if a.mode=="sample":
  assert result["route"]=="audit_sample"
  sample={}
  for family in counts:
   uniq={}
   for _,h,qh in sorted(x for x in rows if x[0]==family):uniq.setdefault(h,qh)
   sample[family]=list(uniq.items())[:12]
  assert all(len(x)==12 for x in sample.values())
  result["sample_sha256"]=hashlib.sha256(json.dumps(sample,sort_keys=True).encode()).hexdigest()
  local=a.out.with_name("v373-private-witness-manifest.json")
  tmp=local.with_suffix('.tmp');tmp.write_text(json.dumps(sample));os.replace(tmp,local)
  result["next"]="manual_verification"
 else:
  assert result["route"]=="audit_yield";result["next"]="expand_source_not_fit"
  result["shortfall"]={k:max(0,12-v) for k,v in counts.items()}
tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));os.replace(tmp,a.out)
print(json.dumps(result),flush=True)


"""V378: checked grouped goal inventory on the frozen V377 pilot only."""
import argparse,hashlib,json,os,re,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--state",type=Path,required=True);p.add_argument("--source",type=Path,required=True)
p.add_argument("--out",type=Path,required=True);p.add_argument("--stage",choices=("inventory","effect"),required=True);p.add_argument("--threads",type=int,required=True)
a=p.parse_args();assert a.threads==1
prior=Path("research_drop_threshold_v376.py")
assert hashlib.sha256(prior.read_bytes()).hexdigest()=="2d42d9543ad0b6743a7465115efe8494d90dfa3cf25a19ac9b2226272c212d99"
source=prior.read_text().split('t=x.out.with_suffix',1)[0]
ctx={}
sys.argv=['read-only','--source',str(a.source),'--state',str(a.state),'--stage','screen','--out','/dev/null','--threads','1']
exec(compile(source,'v376_definitions_for_read_review','exec'),ctx)
screen=json.loads((a.state/'v376.json').read_text())
assert ctx['out']==screen
index={ctx['sig'](p['passage']):p for p in ctx['train'].values()}
grp=re.compile(r"(?<!\d)(\d{1,2})\s+and\s+(?:a\s+)?(\d{1,2})-yard\s+field goal\b",re.I)
out=dict(reviewed=len(ctx['rows']),complete_as_encoded=0,grouped_cases=0,corrected_labels_changed=0)
for h,q,v,t in ctx['rows']:
 s=index[h]['passage'];add=[int(m[1]) for m in grp.finditer(s)]
 if not add:
  out['complete_as_encoded']+=1
  continue
 out['grouped_cases']+=1
 remain=[int(m[2]) for m in grp.finditer(s)]
 assert all(n in v for n in remain)
 changed=int(any(ctx["count"](v,t,o)!=ctx["count"](v+add,t,o) for o in ('gt','ge')))
 out['corrected_labels_changed']+=changed
out['route']='verify_missed_event' if out['grouped_cases'] else 'keep_existing_inventory'
if a.stage=='effect':
 assert {k:v for k,v in json.loads((a.state/'v378.json').read_text()).items() if k!='scope'}==out and out['grouped_cases']>0
 out['finding']='grouped_measurements_must_be_expanded_before_semantic_admission'
out['scope']='grouped-number repair only, not full passage or independent model evaluation'
t=a.out.with_suffix('.tmp');t.write_text(json.dumps(out,indent=2));os.replace(t,a.out);print(json.dumps(out),flush=True)

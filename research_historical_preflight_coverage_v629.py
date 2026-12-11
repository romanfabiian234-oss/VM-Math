"""Retrospective static preflight coverage on the existing single ledger."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from experiment_queue import atomic
from research_vm_launch_preflight_v614 import inspect,job
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--state',type=Path,required=True);a=p.parse_args()
    ledger=json.loads((a.state/'queue.json').read_text());approved=json.loads((a.state/'approved-scripts.json').read_text())
    count=Counter();types=Counter();unique=set()
    for manifest in sorted(Path('experiments').glob('*.json')):
        parsed=json.loads(manifest.read_text())
        if type(parsed) is not dict or not isinstance(parsed.get("jobs"),list):
            count["non_manifest_json_excluded"]+=1;continue
        for id,s,args in job(manifest):
            if id in unique or id not in ledger:continue
            unique.add(id);row=ledger[id]
            try:current=hashlib.sha256(s.read_bytes()).hexdigest()
            except OSError:count['unavailable_script']+=1;continue
            if approved.get(s.name)!=current:count['nonmatching_approved_source']+=1;continue
            status=row['status']
            if status not in ('complete','failed'):continue
            z=inspect(s,args);count[status+'_checked']+=1;count[status+'_flagged']+=bool(z)
            for k in {w['type'] for w in z}:types[status+'_'+k]+=1
            if status=='failed' and row.get('exit') is None:count['unverified_process_exit']+=1
    atomic(a.out,dict(route='preflight_historical_coverage_static',checks=count,warning_breakdown=types,
       limits='Read-only history replay for manifests whose current scripts match the local review digest. A warning on a success may be a false alarm; a warning on a failure can be latent and not its first cause. The remaining failures are not evidence of resource exhaustion, and a compile/argv pass is not a promise to avoid future failures. No changes to admission, no launches, no retry of historical jobs.'))
if __name__=='__main__':main()

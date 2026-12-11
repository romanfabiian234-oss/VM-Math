"""Preregister indices for a source-separated, never-fit diagnostic; no key inspection."""
import argparse,json,re
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
from audit_nl4opt_bound_scope_v246 import PINS
from research_held_overlap_v480 import norm,ranking
from experiment_queue import atomic

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    x=a.input.read_bytes()
    assert sha256(x).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    blocked={213,598,350,589,497,94,226,579,278,140,139,303}
    registry=[(r['index'],r['type'],r['question']) for r in json.loads(x) if r['type'].startswith('linear-') and r['index'] not in blocked]
    text=[norm(z,True) for _,_,z in registry]
    maxscore=[0.0]*len(text);maxcontain=[0.0]*len(text)
    for k,h in PINS.items():
        b=(a.train/(k+'.jsonl')).read_bytes();assert sha256(b).hexdigest()==h
        rows=[norm(next(iter(json.loads(raw).values()))['document'],True) for raw in b.splitlines()]
        # Jaccard masks values and compares word order; moderate threshold to avoid copied wording.
        for s,c,w,i,j in ranking(text,rows):
            maxscore[i]=max(maxscore[i],s);maxcontain[i]=max(maxcontain[i],c if w>=8 else 0)
    accepted=defaultdict(list);rejected=Counter()
    LO=r'(?i)\b(?:at least|minimum|not less|no less|or more|lower bound)\b'
    HI=r'(?i)\b(?:at most|maximum|not more|no more|or fewer|upper bound|up to|limited to)\b'
    for j,(i,t,s) in enumerate(registry):
        if maxscore[j]>=.25 or maxcontain[j]>=.60:
            rejected['source_overlap']+=1;continue
        if len(text[j])>450:
            rejected['token_scope']+=1;continue
        cue=int(bool(re.search(LO,s)))+int(bool(re.search(HI,s)))
        accepted[(t,cue)].append((i,round(maxscore[j],6)))
    selected={}
    for (t,cue),group in sorted(accepted.items()):
        selected[f'{t}_cue_types_{cue}']={
         'pool':len(group),'fixed_sample':sorted(group,key=lambda z:sha256(('V482 independent scope '+str(z[0])).encode()).digest())[:5]}
    atomic(a.out,dict(route='held_clean_scope_design',linear_after_previous_panel=len(registry),rejected=dict(rejected),
        groups=selected,preregistration='Inspect sampled prompts without keys or weights. Ignore numbers used only as rates, budgets under alternate stated branches, table entries requiring prior structure, or preferences that do not impose caps. Include independently justified upper/lower anchors; separate implied or nonbinding/citation outcomes. No weighting this curated panel as random model performance.'))
if __name__=='__main__':main()

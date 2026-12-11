"""Aggregate admission audit of a held author benchmark, not training or scoring."""
import argparse
from collections import Counter
from hashlib import sha256
import json,re
from pathlib import Path
from unicodedata import normalize
from experiment_queue import atomic

def norm(s):return ' '.join(re.findall(r'\w+',normalize('NFKC',s).lower()))
def prompts(path):
    if path.suffix=='.jsonl': rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else: rows=json.loads(path.read_text())
    out=[]
    for row in rows:
        strings=[row.get(k) for k in ('question','Question','Problem','Body','sQuestion','input')]
        strings=[v for v in strings if isinstance(v,str)]
        out.extend(strings)
        if isinstance(row.get('Body'),str) and isinstance(row.get('Question'),str):out.append(row['Body']+' '+row['Question'])
    return {norm(s) for s in out if s}

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--input',type=Path,required=True)
    cli.add_argument('--compare',type=Path,action='append',default=[]);cli.add_argument('--threads',type=int,required=True);args=cli.parse_args()
    content=args.input.read_bytes();assert sha256(content).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    rows=json.loads(content);assert len(rows)==605 and len({r['index'] for r in rows})==605
    assert {tuple(sorted(r)) for r in rows}=={('index','question','results','type')}
    order=lambda r:sha256(('V472 audit panel 1:'+str(r['index'])).encode()).digest()
    linear=set(r['type'] for r in rows if 'linear' in r['type'].lower() and 'non' not in r['type'].lower())
    auditlist=[]
    for kind in sorted(linear):
        subset=[r for r in rows if r['type']==kind]
        auditlist.extend(dict(index=r['index'],type=kind) for r in sorted(subset,key=order)[:6])
    overlaps={p.name:len(prompts(p)&{norm(r['question']) for r in rows}) for p in args.compare}
    size_hist=Counter(len(r['results']) for r in rows)
    kind_hist=Counter(r['type'] for r in rows)
    raw_fields=list(rows[0].keys())
    atomic(args.out,dict(route='holdout_release_gate',source_article='2407.09887',count=len(rows),types=kind_hist,
        released_fields=raw_fields,results_size_histogram=size_hist,exact_normalized_prompt_overlap=overlaps,
        repeated_normalized_text=len(rows)-len({norm(r['question']) for r in rows}),
        results_values_type_histogram=Counter(type(x).__name__ for r in rows for x in r['results'].values()),
        prereview_holdout_panel=auditlist,spoken_audit='No structured author domain/objective/constraint annotations in this release. Aggregate scan only, no learned supervision. Audit panel selected by stable index hash within type, not by result.'))
if __name__=='__main__':main()

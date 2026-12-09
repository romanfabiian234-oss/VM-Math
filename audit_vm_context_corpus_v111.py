"""Bounded, TRAIN-only same-world DAG candidate screen and queue branches."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import tempfile
from time import process_time

from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH, SOURCE_SHA256, training_rows

TOKEN=re.compile(r"[a-z]+(?:['’][a-z]+)?|[0-9]+")
LAST=re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9])')
SCHEMA='vm-context-corpus-v111'


def cut(prompt):
    bits=LAST.split(prompt.strip())
    if len(bits)<2 or not bits[-1].endswith('?'):
        return None
    return TOKEN.findall(' '.join(bits[:-1]).lower()),TOKEN.findall(bits[-1].lower())


def program(row):
    return tuple((s['op'],tuple(s['left']),tuple(s['right'])) for s in row['path'])


def digest(items):
    return sha256(json.dumps(items,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def scan(path):
    rows=training_rows(path,127,False)
    g=[]; s=Counter(); pairs=[]
    if len(rows)!=381:raise ValueError('pinned V79 TRAIN cohort size changed')
    for row in rows:
        parts=cut(row['prompt'])
        if parts is None:
            s['no_explicit_final_question_boundary']+=1
            continue
        b,q=parts
        nums=tuple(int(row['prompt'][u:v]) for u,v in row['numeric_char_spans'])
        if len(b)<5 or not q:continue
        g.append((row,b,q,nums,set(x for x in b if x.isalpha())))
    for a,b in combinations(g,2):
        ar,ab,aq,an,aw=a
        br,bb,bq,bn,bw=b
        if aq==bq or ar['answer']==br['answer'] or program(ar)==program(br):continue
        union=len(aw|bw)
        if not union:continue
        jac=len(aw&bw)/union
        if jac>=.65:
            s['changed_goal_body_jaccard_ge65']+=1
            if an!=bn:s['ge65_changed_numeric_inventory']+=1
        if an!=bn or jac<.70:continue
        seq=SequenceMatcher(None,ab,bb,autojunk=False).ratio()
        if seq<.75:continue
        exact=ab==bb
        s['candidate_exact_body' if exact else 'candidate_near_body']+=1
        pairs.append((ar['id'],br['id'],int(jac*10000),int(seq*10000),exact))
    return dict(strict_rows=len(rows),segmented_rows=len(g),reasons=s,candidate_count=len(pairs),
                candidate_fingerprint=digest(pairs),
                scope='Pinned official TRAIN, frozen V79 cap127 ±× subset only. Same raw numeric occurrence values/order, changed question and answer and program, exact or lexical near body heuristic; this is not semantic verification.'),pairs


def upstream(path, receipt, admission):
    if path is None:raise ValueError('--upstream screen receipt is required')
    raw=path.read_bytes()
    if len(raw)>100000:raise ValueError('oversize upstream receipt')
    old=json.loads(raw)
    expected='review' if receipt['candidate_count'] else 'reject'
    if (old.get('schema'),old.get('phase'),old.get('source_sha256'),old.get('admission'),old.get('candidate_fingerprint')) != (
            SCHEMA,'screen',SOURCE_SHA256,expected,receipt['candidate_fingerprint']) or expected!=admission:
        raise ValueError('upstream phase, branch, source or candidate digest mismatch')
    return sha256(raw).hexdigest()


def run(path,phase,up=None):
    t=process_time()
    rec,pairs=scan(path)
    admission='review' if pairs else 'reject'
    result=dict(rec,schema=SCHEMA,phase=phase,source_sha256=SOURCE_SHA256,admission=admission)
    if phase=='review':
        result['upstream_sha256']=upstream(up,rec,'review')
        result['review_count_by_similarity_band']=dict(Counter(
            'exact_body_pending_human' if exact else 'near_ge90_pending_human' if seq>=9000 else
            'near_75_90_pending_human' for _,_,_,seq,exact in pairs))
        result['review_decision']='manual_semantic_verification_required; no examples released or promoted'
    elif phase=='reject':
        result['upstream_sha256']=upstream(up,rec,'reject')
        result['rejection_evidence']='No exact or near same ordered-numeral story passes. Relaxed lexical-only pairs may alter the underlying story values, so they cannot demonstrate a query-only contrast.'
        # A useful next action without changing the corpus or reinterpreting
        # annotations: authorization of a separate original paired probe.
        result['recommended_next_scope']='original matched question swaps; verify two complete plans independently, with held-by-source splits'
    elif up is not None:
        raise ValueError('screen does not accept an upstream receipt')
    result['cpu_seconds']=round(process_time()-t,6)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=SOURCE_PATH)
    p.add_argument('--phase',choices=('screen','review','reject'),required=True)
    p.add_argument('--upstream',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args()
    if not 1<=a.threads<=8:p.error('--threads must be between 1 and 8; scanner is single-threaded')
    if any(a.out.resolve()==x.resolve() for x in (a.input,a.upstream) if x is not None):
        p.error('refusing to overwrite source or upstream receipt')
    result=run(a.input,a.phase,a.upstream)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=a.out.parent,delete=False) as f:
        part=Path(f.name)
        json.dump(result,f,sort_keys=True,indent=2)
        f.write('\n')
    part.replace(a.out)


if __name__=='__main__':
    main()

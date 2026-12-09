"""Pin and audit original *SEM 2012 CD-SCO event annotations without publishing rows."""
import argparse, re, json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from experiment_queue import atomic
PINS={
 'training-09032012':'560af62f6d3972f307d2553805305928a22efc24ca30ecba41472dd244aa5381',
 'dev-09032012':'f86c55e7817636755b544e753658295abe35aa6aae35f7d591e1f18d6930b186',
 'test-cardboard-GOLD':'abf36bc48d5bc3648c738fa4110a183eef72a72b8db34f720dae4a17e90456bd',
 'test-circle-GOLD':'4a151c8ea5dbc81fe0617997410fe3a35b5dccf873b7a5023a367e4612a2e1d4',
}
# Exclude ambiguous multiple cues and affix-on-target cases from this test.
def build(root):
 result={}; groups={}; used=set()
 for file,sig in PINS.items():
    raw=(root/(file+'.txt')).read_bytes(); assert sha256(raw).hexdigest()==sig
    keep=[]; count=Counter()
    for block in re.split(r'\n[ \t]*\n',raw.decode('utf-8').strip()):
        lines=[line.split('\t') for line in block.splitlines() if line.strip()]
        assert len({tuple(row[:2]) for row in lines})==1
        assert [int(row[2]) for row in lines]==list(range(len(lines)))
        count['sentences']+=1
        if len(lines)>96: continue
        tok=tuple(re.sub(r'\d+','<num>',r[3].lower()) for r in lines)
        widths={len(r) for r in lines}
        if widths!={10}: continue
        cue=[i for i,r in enumerate(lines) if r[7]!='_']
        event=[i for i,r in enumerate(lines) if r[9]!='_']
        verbs=[i for i,r in enumerate(lines) if r[5].startswith('VB')]
        if len(cue)!=1 or lines[cue[0]][7].lower()!=lines[cue[0]][3].lower(): continue
        if len(event)!=1 or event[0] not in verbs or event[0]==cue[0]: continue
        count['target_verbal']+=1
        cand=[i for i in verbs if i!=cue[0]]
        if len(cand)<2: continue
        if tok in used:
            count['duplicate']+=1;continue
        used.add(tok)
        idx=event[0]; k=cue[0]
        sc=[i for i,r in enumerate(lines) if r[8]!='_']
        if any(i in sc and i!=idx for i in cand): count['in_scope_distractor']+=1
        if len([i for i in cand if min(abs(c-k) for c in cand)==abs(i-k)])>1: count['nearest_tie']+=1
        count['nearest_correct']+=int(idx==min(cand,key=lambda i:(abs(i-k),i)))
        keep.append((tok,k,cand,idx))
    result[file]=dict(count,eligible=len(keep),seal=sha256(json.dumps(keep,separators=(',',':')).encode()).hexdigest())
    groups[file]=keep
 return dict(splits=result,admitted=len(groups['training-09032012'])>=150 and min(len(groups[k]) for k in PINS if k.startswith('test'))>=15 and sum(len(groups[k]) for k in PINS if k.startswith('test'))>=50),groups
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',choices=[1],type=int,required=True)
 a=p.parse_args()
 atomic(a.out,build(a.root)[0])

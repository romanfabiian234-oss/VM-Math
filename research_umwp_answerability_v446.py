"""Offline UMWP pair admission and lexical trigger confounds; not model evaluation."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,re
from experiment_queue import atomic

SHA='e8840e8383357238a08e9c5028e4758ceceb369e1db31c64678b0f851c9c9e73'
SRC='https://github.com/Yuki-Asuuna/UMWP/blob/1b3ae0fae01a6c6f178361c716bbb4f7d7d54c3c/data/StandardDataset.jsonl'
WORDS=re.compile(r"\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?|[^\w\s]")
PREFIXES={('more','than'):'strict_lower',('greater','than'):'strict_lower',
          ('less','than'):'strict_upper',('fewer','than'):'strict_upper',
          ('at','least'):'inclusive_lower',('at','most'):'inclusive_upper',
          ('no','more','than'):'inclusive_upper',('no','less','than'):'inclusive_lower'}
def words(s):
    return tuple(WORDS.findall(s.lower().replace("’","'")))
def positions(t):
    for i in range(len(t)):
        for p,k in PREFIXES.items():
            j=i+len(p)
            if t[i:j]==p and j<len(t) and re.fullmatch(r'[1-9][0-9]*',t[j]):
                yield (i,j,p,k)
def surface_mask(x):
    return tuple('<n>' if z[0].isdigit() else z for z in x)

def inspect(raw):
    rows={r['id']:r for r in map(json.loads,raw.splitlines())}
    assert len(rows)==5200
    counts=Counter();lex=Counter();roots=collections_of_roots()
    eligible=[]; quarantine=Counter()
    for rid,r in rows.items():
        if r['answerable']:continue
        assert len(r['relevant_ids'])==1
        if r['answer'] is not None:
            quarantine[str(r['category'])]+=1
            continue
        par=rows[r['relevant_ids'][0]]
        assert par['answerable'] and par['source']==r['source']
        left=words(par['question']); right=words(r['question'])
        cat=r['category'];src=r['source']
        lpos=list(positions(left));rpos=list(positions(right))
        key=(src,cat)
        counts[key]+=1
        if lpos:lex[(key,'parent_already_triggered')]+=1
        if rpos and not lpos:lex[(key,'lexically_separated')]+=1
        if cat!=2:continue
        candidates=[(i,j,p,k) for i,j,p,k in rpos if right[:i]+right[j:]==left]
        if len(candidates)!=1:continue
        i,j,p,k=candidates[0]
        if ' '.join(right[:i]).endswith('how many'):continue
        if not left or left[-1]!='?' or right[-1]!='?':continue
        pivot=int(right[j])
        if k.endswith('upper') and pivot<=2:continue
        root=sha256(' '.join(surface_mask(left)).encode()).hexdigest()
        if root in roots['distinct']:continue
        roots['distinct'].add(root)
        roots['by_source'][src]+=1;roots['by_relation'][k]+=1
        eligible.append({'source':src,'category':cat,'direction':k,'id':rid,'parent_id':par['id'],
                         'added_tokens':list(p),'digit':pivot,'number_token_index':i})
    groups=[]
    for key,n in sorted(counts.items()):
        groups.append(dict(source=key[0],category=key[1],n=n,
                           parent_already_triggered=lex[(key,'parent_already_triggered')],
                           lexically_separated=lex[(key,'lexically_separated')]))
    return dict(route='umwp_human_bound_pair_admission',dataset_sha256=SHA,release=SRC,
        pairs=eligible,root_count=len(eligible),by_source=dict(roots['by_source']),
        by_relation=dict(roots['by_relation']),lexical_baseline=groups,quarantined_nonnull_answers=dict(quarantine),
        admission='Exact one comparison qualifier added before same positive integer. Does not prove the modified fact is essential or change a correct answer; those require exact independent traces and witnesses.')

def collections_of_roots():
    return {'distinct':set(),'by_source':Counter(),'by_relation':Counter()}

def main():
    p=ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();b=a.source.read_bytes()
    assert sha256(b).hexdigest()==SHA
    r=inspect(b)
    atomic(a.out,r)
    print({k:r[k] for k in ('route','root_count','by_source','by_relation')},flush=True)
if __name__=='__main__':main()

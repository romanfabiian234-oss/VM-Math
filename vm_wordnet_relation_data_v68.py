"""Pinned Open English WordNet 2024 relation sampling; no raw data export.

Attribution: Princeton WordNet and the Open English WordNet Community.
Source is CC BY 4.0. Positives share a native synset; negatives have no
known shared synset or direct native relation, not certified antonyms.
"""
from collections import Counter,defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
import re
import sys
from time import process_time
from xml.etree import ElementTree as ET

SOURCE_PATH=Path('/tmp/vm-oewn2024-v68.xml.gz')
SOURCE_URL='https://en-word.net/static/english-wordnet-2024.xml.gz'
SOURCE_RELEASE='https://github.com/globalwordnet/english-wordnet/releases/tag/2024-edition'
SOURCE_SHA256='e1f633b0a93758cae34ea27c44c4dad310a8af2467b155f99dd6673af697e875'
LICENSE='https://creativecommons.org/licenses/by/4.0/'
AUTHORSHIP='Princeton WordNet and the Open English WordNet Community'
POS=('n','v','a','r')
WORD=re.compile(r'[A-Za-z]{2,24}\Z')
EXTERNAL_DTD=b'<!DOCTYPE LexicalResource SYSTEM "http://globalwordnet.github.io/schemas/WN-LMF-1.3.dtd">'
MAX_XML=140_000_000


def _local(tag):
    return tag.rsplit('}',1)[-1]


class _Guard:
    def __init__(self,compressed):
        self.stream=gzip.GzipFile(fileobj=compressed)
        self.count=0; self.tail=b''

    def read(self,size):
        data=self.stream.read(size)
        self.count+=len(data)
        if self.count>MAX_XML:
            raise ValueError('XML inflated size exceeded')
        scan=self.tail+data
        # The standard ElementTree parser does not fetch the exact external
        # author DTD. Stop on any other header or entity declaration.
        if b'<!ENTITY' in scan.upper():
            raise ValueError('entity declaration refused')
        at=scan.upper().find(b'<!DOCTYPE')
        if at>=0 and len(scan)-at>=len(EXTERNAL_DTD):
            if scan[at:at+len(EXTERNAL_DTD)]!=EXTERNAL_DTD or self.count-len(data)-len(self.tail)+at>=512:
                raise ValueError('unexpected DTD declaration')
        self.tail=scan[-max(128,len(EXTERNAL_DTD)):]
        return data


def _coarse_pos(p):
    return 'a' if p=='s' else p


def _pair(a,b):
    return (a,b) if a<b else (b,a)


def _partition(word):
    # Stronger than pair separation: no normalized lemma can cross splits.
    return 'dev' if int.from_bytes(sha256(('v68-lemma-v1:'+word).encode()).digest()[:4],'big')%100<24 else 'train'


def _parse(stream):
    senses=defaultdict(set); synmembers=defaultdict(set)
    native_synset=defaultdict(set); pools=defaultdict(set); lexical_sense_owner={}
    raw_lexical_relations=[]
    counts=Counter(); synpos={}
    stack=[]
    for event,item in ET.iterparse(stream,events=('start','end')):
        tag=_local(item.tag)
        if event=='start':
            stack.append(item)
            if tag=='Lexicon':
                if item.get('id')!='oewn' or item.get('version')!='2024' or not item.get('license','').rstrip('/').endswith('/by/4.0'):
                    raise ValueError('unexpected WordNet release metadata')
                counts['lexica']+=1
            continue
        if tag=='LexicalEntry':
            counts['lexical_entries']+=1
            lemma=next((ch for ch in item if _local(ch.tag)=='Lemma'),None)
            if lemma is not None and WORD.fullmatch(lemma.get('writtenForm','')):
                w=sys.intern(lemma.get('writtenForm').lower())
                p=_coarse_pos(lemma.get('partOfSpeech'))
                children=[ch for ch in item if _local(ch.tag)=='Sense' and ch.get('synset')]
                if p in POS and children:
                    pools[p].add(w)
                for ch in children:
                    s=sys.intern(ch.get('synset')); sid=ch.get('id')
                    senses[w].add(s);synmembers[s].add(w)
                    if sid:
                        sid=sys.intern(sid);lexical_sense_owner[sid]=w
                        for rel in ch:
                            if _local(rel.tag)=='SenseRelation' and rel.get('target'):
                                raw_lexical_relations.append((sid,sys.intern(rel.get('target'))))
            stack[-2].remove(item);item.clear()
        elif tag=='Synset':
            sid=item.get('id')
            if not sid:
                raise ValueError('missing synset ID')
            sid=sys.intern(sid)
            counts['synsets']+=1
            p=_coarse_pos(item.get('partOfSpeech'))
            if p in POS:
                synpos[sid]=p
            for rel in item:
                if _local(rel.tag)=='SynsetRelation' and rel.get('target'):
                    t=sys.intern(rel.get('target'))
                    native_synset[sid].add(t); native_synset[t].add(sid)
            stack[-2].remove(item);item.clear()
        assert stack.pop() is item
    assert not stack and counts['lexica']==1
    native_lexical=set()
    for a,b in raw_lexical_relations:
        if a in lexical_sense_owner and b in lexical_sense_owner:
            x,y=lexical_sense_owner[a],lexical_sense_owner[b]
            if x!=y:native_lexical.add(_pair(x,y))
    counts['usable_lemmas']=len(senses)
    counts['native_synset_direct_undirected']=sum(map(len,native_synset.values()))//2
    counts['native_lexical_relations']=len(native_lexical)
    all_positive={}
    candidate=defaultdict(set)
    for s,members in sorted(synmembers.items()):
        p=synpos.get(s)
        for a,b in combinations(sorted(members),2):
            if p in POS:
                all_positive.setdefault((a,b),set()).add(p)
            else:
                all_positive.setdefault((a,b),set())
    for (a,b),ps in all_positive.items():
        one,two=_partition(a),_partition(b)
        if one!=two:
            counts['cross_partition_positive_edges_discarded']+=1
        elif ps:
            # Deduplicate globally even if this pair is synonymous in several POS.
            p=next(k for k in POS if k in ps)
            candidate[(one,p)].add((a,b))
    counts['native_positive_unique_edges']=len(all_positive)
    counts['same_split_positive_edges']=sum(map(len,candidate.values()))
    return senses,native_synset,native_lexical,all_positive,candidate,pools,dict(counts)


@lru_cache(maxsize=1)
def _index(path):
    with Path(path).open('rb') as f:
        h=sha256()
        while block:=f.read(1<<20):
            h.update(block)
        if h.hexdigest()!=SOURCE_SHA256:
            raise ValueError('not pinned official OEWN 2024 compressed bytes')
        f.seek(0)
        return _parse(_Guard(f))


def _native(a,b,senses,native_synset,native_lexical,all_positive):
    if a==b:return True
    pair=_pair(a,b)
    if pair in all_positive or pair in native_lexical:
        return True
    sa,sb=senses[a],senses[b]
    return bool(sa & sb or any(native_synset.get(s,set()) & sb for s in sa))


def _sample(seed,parents,source,split):
    if type(parents) is not int or not 1<=parents<=10000:
        raise ValueError('parents must be an integer from 1 to 10000')
    data=_index(str(Path(source).resolve()))
    senses,relations,native_lexical,positives,candidates,pools,_=data
    rng=Random(f'vm-oewn24-v68/v1/{split}/{seed}')
    per_pos={p:sorted(candidates.get((split,p),())) for p in POS}
    by_length={p:defaultdict(list) for p in POS}
    for p in POS:
        rng.shuffle(per_pos[p])
        for w in sorted(pools[p]):
            if _partition(w)==split:
                by_length[p][len(w)].append(w)
    due=[]
    for round_ in range(max(map(len,per_pos.values()))):
        for p in POS:
            if round_<len(per_pos[p]):
                due.append((p,per_pos[p][round_]))
            if len(due)==parents: break
        if len(due)==parents: break
    if len(due)<parents:
        raise ValueError('not enough retained same-split positive edges')
    neg_seen=set(); rows=[]
    for j,(p,(a,b)) in enumerate(due):
        anchor,match=(a,b) if rng.randrange(2) else (b,a)
        pool=by_length[p]
        widths=list(range(max(2,len(match)-1),min(24,len(match)+1)+1))
        rng.shuffle(widths)
        found=None
        for i in range(420):
            d=widths[i%len(widths)] if i<320 else rng.randrange(2,25)
            bucket=pool.get(d)
            if not bucket:continue
            rival=rng.choice(bucket); pair=_pair(anchor,rival)
            if pair not in neg_seen and not _native(anchor,rival,senses,relations,native_lexical,positives):
                found=pair
                break
        if found is None:
            raise RuntimeError('could not produce a verified same-POS native-edge-free negative')
        neg_seen.add(found)
        group=f'oewn24-v68-{split}-{seed}-{j:05d}'
        for label,pair in ((1,(a,b)),(0,found)):
            u,v=pair if rng.randrange(2) else pair[::-1]
            assert _partition(u)==_partition(v)==split
            assert u!=v and u in pools[p] and v in pools[p]
            rows.append(dict(id=f'{group}-{label}',parent=group,left=u,right=v,label=label,pos=p))
    assert len({_pair(r['left'],r['right']) for r in rows})==2*parents
    return rows


def training_rows(seed=37,parents=5000,source=SOURCE_PATH):
    return _sample(seed,parents,source,'train')


def development_rows(seed=37,parents=500,source=SOURCE_PATH):
    return _sample(seed,parents,source,'dev')


def audit(seed=37,parents=5000,dev_parents=500,source=SOURCE_PATH):
    now=process_time()
    a=training_rows(seed,parents,source)
    b=development_rows(seed,dev_parents,source)
    vocab=lambda r:{w for row in r for w in (row['left'],row['right'])}
    va,vb=vocab(a),vocab(b)
    assert not va&vb
    idx=_index(str(Path(source).resolve()))
    def summary(rows):
        c=Counter((r['pos'],r['label']) for r in rows)
        assert all(c[(p,0)]==c[(p,1)] for p in POS)
        pack=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
        return {'rows':len(rows),'words':len(vocab(rows)),
                'by_pos_label':{f'{p}:{l}':n for (p,l),n in sorted(c.items())},
                'row_sha256':sha256(pack).hexdigest()}
    return {'source':SOURCE_URL,'release':SOURCE_RELEASE,'compressed_sha256':SOURCE_SHA256,
            'attribution':AUTHORSHIP,'license':LICENSE,'seed':seed,'source_index':idx[-1],
            'retained_positive_edges_by_split_pos':{f'{s}:{p}':len(v) for (s,p),v in sorted(idx[4].items())},
            'train':summary(a),'dev':summary(b),'train_dev_lemma_overlap':len(va&vb),
            'limits':['Lowercase ASCII single lexical token, length 2–24; POS a/s merged.',
                      'Absence of native edge is not proof of semantic incompatibility across contexts.',
                      'Dev is lemma-disjoint, not proven synset-disjoint: different word subsets of a synset can occur in both.',
                      'Raw fetched resource and generated rows remain local; no training or independent fixture access.'],
            'cpu_seconds':process_time()-now}

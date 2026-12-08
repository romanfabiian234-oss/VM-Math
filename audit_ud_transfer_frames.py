"""Pinned UD English-EWT TRAIN dependency candidate audit; not semantic annotations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

SOURCE_SHA = 'fa6b2c9fc048273ee52f9609bcdc5880df366b6b72847e01a353259ea78c2a37'
SOURCE = 'https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/6b021622f3ab7902730f313fa5955a8b8cdd52b8/en_ewt-ud-train.conllu'
LICENSE = 'https://github.com/UniversalDependencies/UD_English-EWT/blob/6b021622f3ab7902730f313fa5955a8b8cdd52b8/LICENSE.txt'
OUT = {'give','hand','send','deliver','pass','lend','offer','donate','transfer','bring','return','ship','sell'}
IN = {'receive','accept','buy','borrow','take','collect','obtain','acquire'}
SET = OUT|IN
NOMINAL = {'NOUN','PROPN','PRON','NUM'}


def sentences(blob):
    for chunk in blob.decode('utf-8').strip().split('\n\n'):
        sent={}
        for line in chunk.splitlines():
            if line.startswith('#'): continue
            x=line.split('\t')
            if len(x)!=10 or not x[0].isdigit(): continue
            ix=int(x[0])
            sent[ix]={'id':ix,'form':x[1],'lemma':x[2].lower(),'upos':x[3],'head':int(x[6]),'rel':x[7]}
        if sent:
            yield sent


def candidates(sentence):
    children=defaultdict(list)
    for v in sentence.values():
        children[v['head']].append(v)
    for v in sentence.values():
        lemma=v['lemma']
        if v['upos']!='VERB' or lemma not in SET: continue
        kids=children[v['id']]
        subj=[k for k in kids if k['rel']=='nsubj' and k['upos'] in NOMINAL]
        obj=[k for k in kids if k['rel']=='obj' and k['upos'] in NOMINAL]
        passive=any(k['rel'] in ('nsubj:pass','aux:pass') for k in kids)
        preposition='to' if lemma in OUT else 'from'
        endpoints={}
        for k in kids:
            if k['upos'] not in NOMINAL: continue
            if k['rel']=='iobj' and lemma in OUT:
                endpoints[k['id']]=(k,'iobj')
            elif k['rel'].split(':')[0] in ('obl','nmod') and any(
                z['rel']=='case' and z['lemma']==preposition for z in children[k['id']]
            ):
                endpoints[k['id']]=(k,k['rel']+':'+preposition)
        row={'lemma':lemma,'direction':'outgoing' if lemma in OUT else 'incoming',
             'obj_num':False,'near_num':False,'pointers':None,'endpoint_type':None}
        if passive:
            row['gate']='passive'
        elif len(subj)!=1:
            row['gate']='no_unique_explicit_nominal_subject'
        elif len(obj)!=1:
            row['gate']='no_unique_explicit_nominal_object'
        elif len(endpoints)!=1:
            row['gate']='no_unique_annotated_endpoint'
        else:
            endpoint,kind=next(iter(endpoints.values()))
            actor,obj0=subj[0],obj[0]
            a,b=(actor,endpoint) if lemma in OUT else (endpoint,actor)
            ids=(v['id'],a['id'],b['id'],obj0['id'])
            assert len(set(ids))==4
            row['gate']='candidate'
            row['pointers']=ids
            row['endpoint_type']=kind
            row['obj_num']=obj0['upos']=='NUM' or any(
                k['upos']=='NUM' and k['rel']=='nummod' for k in children[obj0['id']]
            )
            row['near_num']=any(k['upos']=='NUM' and abs(k['id']-obj0['id'])<=2 for k in sentence.values())
        yield row


def audit(blob):
    stats=Counter(); lemmas=defaultdict(Counter); endpoints=Counter()
    fingerprints=hashlib.sha256(); candidate_sentences=set()
    for i,sent in enumerate(sentences(blob)):
        stats['sentences']+=1; stats['syntactic_tokens']+=len(sent)
        for row in candidates(sent):
            stats['listed_verb_predicates']+=1
            g=row['gate']
            stats[g]+=1
            lemmas[row['lemma']][g]+=1
            if g!='candidate': continue
            candidate_sentences.add(i)
            endpoints[row['endpoint_type']]+=1
            stats['candidate_'+row['direction']]+=1
            for attr in ('obj_num','near_num'):
                stats['candidate_'+attr]+=int(row[attr])
                lemmas[row['lemma']][attr]+=int(row[attr])
            fingerprints.update(json.dumps([i,*row['pointers']],separators=(',',':')).encode()+b'\n')
    return {'counts':dict(stats),'candidate_sentences':len(candidate_sentences),
            'per_lemma':dict(lemmas),'endpoint_types':dict(endpoints),
            'candidate_pointer_sha256':fingerprints.hexdigest()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=1)
    a=p.parse_args()
    if a.threads!=1: p.error('serial audit only')
    start=time.process_time()
    blob=a.source.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=SOURCE_SHA: p.error('not pinned TRAIN artifact')
    summary={'source':SOURCE,'source_sha256':SOURCE_SHA,'split':'train','license':LICENSE,
             'license_name':'CC BY-SA 4.0','results':audit(blob),
             'limitations':['Active syntactic candidates, no ground-truth transfer semantic roles.',
                            'Numeral modifier of the annotated object is quantity evidence, not proof of transferred physical stock.',
                            'Near number is NUM within ±2 syntactic tokens from object head; may be unrelated.',
                            'Passive, omitted arguments, complex endpoints and other predicates excluded.'],
             'cpu_seconds':time.process_time()-start}
    dest=a.out if a.out.suffix=='.json' else a.out/'result.json'
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()

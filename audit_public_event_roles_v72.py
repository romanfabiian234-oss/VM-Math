"""Content-free English event-role availability/UD split audit; no fit or external code."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

import audit_ud_transfer_frames as ewt

DEV=Path('/tmp/vm-ud-ewt-r219-dev-v72.conllu')
DEV_SHA='ebd876f58675824910a380e1c28145739856a0d595fc44851d577d0e7047f356'
TRAIN=Path('/tmp/vm-ud-ewt-r219-train.conllu')
UP='https://universalpropositions.github.io/#languages'
PB='https://github.com/propbank/propbank-release#what-is-the-data'
README='https://github.com/UniversalDependencies/UD_English-EWT/blob/6b021622f3ab7902730f313fa5955a8b8cdd52b8/README.md'


def _scan(path,pin):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=pin:raise ValueError('unexpected UD source')
    docs=set(); verbs=set(); transfer=set(); counts=Counter(); tuple_cols=Counter()
    for chunk in raw.decode('utf8').strip().split('\n\n'):
        sent={}
        for line in chunk.splitlines():
            if line.startswith('# newdoc id = '):
                docs.add(line.partition(' = ')[2])
            if line.startswith('#'):continue
            row=line.split('\t')
            if not row[0].isdigit():continue
            tuple_cols[len(row)]+=1
            if len(row)!=10:continue
            i=int(row[0]); sent[i]={'id':i,'form':row[1],'lemma':row[2].lower(),'upos':row[3],'head':int(row[6]),'rel':row[7]}
        if not sent:continue
        counts['sentences']+=1
        verbs.update(r['lemma'] for r in sent.values() if r['upos']=='VERB' and r['lemma']!='_')
        by_head=defaultdict(list)
        for w in sent.values():by_head[w['head']].append(w)
        for opp in ewt.candidates(sent):
            if opp['gate']!='candidate':continue
            counts['syntactic_transfer_candidates']+=1
            transfer.add(opp['lemma'])
            counts['object_num_POS']+=opp['obj_num']
            obj=sent[opp['pointers'][-1]]
            atoms=[obj] if obj['upos']=='NUM' else []
            atoms.extend(x for x in by_head[obj['id']] if x['rel']=='nummod' and x['upos']=='NUM')
            counts['object_has_visible_0_127_decimal']+=any(re.fullmatch('[0-9]+',x['form']) and int(x['form'])<=127 for x in atoms)
    return docs,verbs,transfer,counts,tuple_cols


def audit(train=TRAIN,dev=DEV):
    t=process_time()
    a,b=_scan(train,ewt.SOURCE_SHA),_scan(dev,DEV_SHA)
    return {'primary_sources':{'release_UP2':UP,'English_PropBank_standoff_LDC_boundary':PB,'UD_pinned_readme':README},
      'UD_TRAIN_SHA':ewt.SOURCE_SHA,'UD_DEV_SHA':DEV_SHA,
      'UD_TRAIN':dict(a[3],documents=len(a[0]),verb_lemmas=len(a[1]),transfer_candidate_lemmas=len(a[2]),columns=dict(a[4])),
      'UD_DEV':dict(b[3],documents=len(b[0]),verb_lemmas=len(b[1]),transfer_candidate_lemmas=len(b[2]),columns=dict(b[4])),
      'declared_document_overlap':len(a[0]&b[0]),'verb_lemma_overlap':len(a[1]&b[1]),
      'dev_verb_lemmas_unseen_in_train':len(b[1]-a[1]),
      'transfer_candidate_lemma_overlap':len(a[2]&b[2]),
      'dev_transfer_lemmas_unseen_in_train_candidate_set':len(b[2]-a[2]),
      'scope':'UD exact source metadata and dependency proxies only. No PropBank arguments manually inferred.',
      'blocker':'UP2 official targets omit English; English PropBank EWT standoff requires LDC source, '
                'while public UD release has syntax, not aligned predicate/argument gold, and its declared CC BY-SA covers annotations/database.',
      'limitations':['Public UD TRAIN/DEV only. No official TEST or project held opened.',
                     'Document IDs from declared newdoc metadata only; lemma sets are not document split guarantees.',
                     'POS NUM and nummod do not establish semantic quantity role, actor or completed transfer.'],
      'cpu_seconds':process_time()-t}


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True,indent=2))

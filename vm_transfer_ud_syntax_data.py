"""Local-only supervised syntax contrast on pinned English-EWT TRAIN.

Dependency heads are syntactic supervision, not physical source/recipient.
Do not publish source sentences, row labels or derived checkpoint weights.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
import re

SOURCE_PATH = Path('/tmp/vm-ud-ewt-r219-train.conllu')
SOURCE_SHA256 = 'fa6b2c9fc048273ee52f9609bcdc5880df366b6b72847e01a353259ea78c2a37'
SOURCE_COMMIT = '6b021622f3ab7902730f313fa5955a8b8cdd52b8'
LICENSE = 'CC BY-SA 4.0'
TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]",re.UNICODE)
FORBIDDEN = re.compile(
    r"[0-9@/_\\#=+<>]|\b(?:https?|www|e-?mail|phone|fax|contact|username|password|media|profile|twitter|facebook|"
    r"instagram|youtube|reddit|tiktok|discord|gmail|hotmail|address|zip code|url|website)\b|\.[a-zA-Z]{2,4}\b",
    re.IGNORECASE)
NOMINAL = {'NOUN','PRON'}


def _source(blob):
    doc = None
    for chunk in blob.decode().strip().split('\n\n'):
        text=None; words=[]; multi=False
        for line in chunk.splitlines():
            if line.startswith('# newdoc id = '):
                doc=line.partition(' = ')[2]
            elif line.startswith('# text = '):
                text=line.partition(' = ')[2]
            elif not line.startswith('#'):
                x=line.split('\t')
                if len(x)!=10 or not x[0].isdigit():
                    multi=True
                    continue
                words.append(x)
        yield doc,text,words,multi


def _candidates(blob):
    count=Counter(); seen=set(); records=[]
    for doc,text,words,multi in _source(blob):
        count['input_sentences']+=1
        if not doc or not text or multi:
            count['missing_doc_or_text_or_complex_conllu']+=1; continue
        if not 6<=len(words)<=48:
            count['length_out_of_range']+=1; continue
        if FORBIDDEN.search(text) or any(w[3] in ('PROPN','NUM','SYM','X') for w in words):
            count['sensitive_or_nonnarrative_filter']+=1; continue
        ts=TOKEN.findall(text.lower())
        if ts!=[w[1].lower() for w in words] or any(int(w[0])!=i for i,w in enumerate(words,1)):
            count['token_alignment_failure']+=1; continue
        if text.lower() in seen:
            count['duplicate_normalized_sentence']+=1; continue
        children=defaultdict(list)
        for w in words:
            children[w[6]].append(w)
        frames=[]
        for p in words:
            if p[3]!='VERB' or 'VerbForm=Inf' in p[5] or 'Voice=Pass' in p[5]:
                continue
            kids=children[p[0]]
            if any(w[7] in ('nsubj:pass','aux:pass') for w in kids): continue
            subjects=[w for w in kids if w[7]=='nsubj' and w[3] in NOMINAL]
            direct=[w for w in kids if w[7]=='obj' and w[3] in NOMINAL]
            indirect=[w for w in kids if w[7]=='iobj' and w[3] in NOMINAL]
            objects=direct or indirect  # prefer uniquely annotated direct lexical object
            if len(subjects)==len(objects)==1:
                frame=tuple(int(x[0])-1 for x in (p,subjects[0],objects[0]))
                assert len(set(frame))==3
                frames.append(frame)
        if len(frames)!=1:
            count['not_exactly_one_active_subject_object_frame']+=1; continue
        seen.add(text.lower())
        p,s,o=frames[0]
        records.append((len(ts),doc,{'text':text,'predicate':p,'subject':s,'object':o}))
    count['qualified_before_matching']=len(records)
    assert sum(v for k,v in count.items() if k!='input_sentences')==count['input_sentences']
    return records,count


def _hash(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def syntax_rows(seed,arm='ordered',source=SOURCE_PATH,max_rows=6000):
    """Return (rows, aggregate metadata). All rows/checkpoints must stay local."""
    if arm not in ('ordered','permuted'):
        raise ValueError('arm must be ordered or permuted')
    if type(max_rows) is not int or not 2<=max_rows<=6000:
        raise ValueError('max_rows must be 2..6000')
    blob=Path(source).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=SOURCE_SHA256:
        raise ValueError('not pinned EWT TRAIN source')
    raw,count=_candidates(blob)
    shuffle=Random(f'ewt-syntax-match/v1/{seed}')
    strata=defaultdict(lambda:defaultdict(list))
    for n,doc,row in raw:
        strata[n,row['predicate']][doc].append(row)
    out=[]; provenance=[]; stratum_count=0; changed=0
    keys=sorted(strata)
    shuffle.shuffle(keys)
    for key in keys:
        if len(out)>=max_rows-1:
            break
        doc_items=list(strata[key].items())
        shuffle.shuffle(doc_items)
        for _,block in doc_items: shuffle.shuffle(block)
        # Prefix within-document round robin to respect the remaining global cap
        # while retaining cross-document matchability.
        cap=max_rows-len(out)
        ranked=[]
        for depth in range(max(len(block) for _,block in doc_items)):
            for doc,block in doc_items:
                if depth<len(block):
                    ranked.append((doc,block[depth]))
                if len(ranked)==cap: break
            if len(ranked)==cap: break
        blocks=defaultdict(list)
        for doc,row in ranked: blocks[doc].append(row)
        biggest=max(blocks,key=lambda x:len(blocks[x]))
        rest=len(ranked)-len(blocks[biggest])
        blocks[biggest]=blocks[biggest][:rest]
        packed=[(doc,row) for doc,block in blocks.items() for row in block]
        n=len(packed)
        if n<2:
            continue
        largest=max(map(len,blocks.values()))
        shift=shuffle.randint(largest,n-largest)
        stratum_count+=1
        donor_labels=[]
        original_labels=[]
        for i,(doc,row) in enumerate(packed):
            other,donor=packed[(i+shift)%n]
            assert doc!=other and row['predicate']==donor['predicate'] and row['text']!=donor['text']
            orig=(row['subject'],row['object'])
            labels=(donor['subject'],donor['object'])
            donor_labels.append(labels); original_labels.append(orig)
            changed+=labels!=orig
            out.append(dict(row,subject=labels[0],object=labels[1]) if arm=='permuted' else dict(row))
            provenance.append(doc)
        assert Counter(donor_labels)==Counter(original_labels)
    meta={
        'arm':arm,'seed':seed,'counts':dict(count),'rows':len(out),'documents':len(set(provenance)),
        'matched_strata':stratum_count,'permuted_changed_joint_labels':changed,
        'permuted_unchanged_joint_labels':len(out)-changed,'same_document_donors':0,
        'text_predicate_sha256':_hash([(r['text'],r['predicate']) for r in out]),'row_sha256':_hash(out),
        'source_sha256':SOURCE_SHA256,'source_commit':SOURCE_COMMIT,'license':LICENSE,
        'source_split':'train','publication':'local-only',
        'limitations':'Strict automated identifiers and alignment filtering, not an absolute privacy guarantee. '
                      'Frame labels are syntactic subject/object, not semantic roles. Default active direct object '
                      'preferred; unique indirect object allowed when no active direct object is present.',
    }
    return out,meta


syntax_dataset=syntax_rows

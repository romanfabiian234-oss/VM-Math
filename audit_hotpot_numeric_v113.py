"""Scope authentic cross-document numeric supervision; publish aggregates only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time

from experiment_queue import atomic

NUMBER = re.compile(r"(?<![\w.,-])(?:0|[1-9][0-9]{0,8})(?![\w]|[.,]\d)")
PLAIN = re.compile(r"0|[1-9][0-9]{0,8}")
WORD = re.compile(r"[a-z]+")
STOP = frozenset("a an and are as at be by did do does for from how in is it of on or than that the their to was were what when where which who with".split())


def tidy(v):
    return ' '.join(v.casefold().split())


def words(v):
    return set(WORD.findall(tidy(v))) - STOP


def packet(row):
    context=row['context']
    docs=dict(zip(context['title'],context['sentences'],strict=True))
    raw=row['supporting_facts']
    support=list(zip(raw['title'],raw['sent_id'],strict=True))
    if len(docs)!=len(context['title']) or len(set(support))!=len(support) or len({d for d,_ in support}) != 2:
        return None
    if any(d not in docs or type(i) is not int or not 0<=i<len(docs[d]) for d,i in support):
        return None
    return docs,support


def scope(row, blocked_title):
    p=packet(row)
    if p is None:
        return 'invalid_or_not_two_documents',None
    docs,support=p
    if any(tidy(d) in blocked_title for d,_ in support):
        return 'cross_split_support_title',None
    answer=row['answer'].strip()
    if not PLAIN.fullmatch(answer):
        return 'nonnumeric_answer',None
    visible=[(d,i,m.group()) for d,sents in docs.items() for i,s in enumerate(sents)
             for m in NUMBER.finditer(s)]
    locations=[(d,i) for d,i,w in visible if w==answer]
    if len(locations)!=1 or locations[0] not in support:
        return 'ambiguous_or_unsupported_answer_pointer',None
    if len(visible)<3 or len({x for _,_,x in visible})<3:
        return 'insufficient_numerical_distractors',None
    q=words(row['question'])
    # No oracle titles or variable gold-support count leaked to the two-slot comparator.
    lex=sorted([(len(q & words(s)),d,i) for d,sents in docs.items() for i,s in enumerate(sents)],reverse=True)
    top_two={tuple(x[1:]) for x in lex[:2]}
    labels=set(support)
    at={tuple(x[1:]):x[0] for x in lex}
    strict=min(at[x] for x in labels)>max(at[x] for x in at.keys()-labels) if at.keys()-labels else False
    return 'candidate',dict(question_id=row['id'],support_titles=sorted({tidy(d) for d,_ in support}),
        year_shaped=bool(1000<=int(answer)<=2099),eligible_two_slots=len(labels)==2,
        lexical_two_support=len(labels)==2 and top_two==labels,
        lexical_strict_complete=len(labels)==2 and strict,
        zero_lexical_support=any(at[x]==0 for x in labels),
        coverage_within_13=any(len(WORD.findall(docs[d][i]))<=13 for d,i in labels if (d,i)==locations[0]),
        context_sentences=sum(map(len,docs.values())),context_tokens=sum(
            len(WORD.findall(s)) for xs in docs.values() for s in xs))


def audit(root):
    t=process_time()
    rec=json.loads((root/'page-receipt.json').read_bytes())
    parts={'train':[],'validation':[]}
    for r in rec:
        if 'failure' in r:
            continue
        s,off=r['split'],r['offset']
        raw=(root/f'{s}-{off}.json').read_bytes()
        if sha256(raw).hexdigest()!=r['sha256']:
            raise ValueError('page changed after acquisition')
        rows=json.loads(raw)['rows']
        if [x['row_idx'] for x in rows]!=list(range(off,off+r['rows'])):
            raise ValueError('noncontiguous service page')
        parts[s].extend(x['row'] for x in rows)
    if any(not p or len({r['id'] for r in p})!=len(p) for p in parts.values()):
        raise ValueError('source incomplete or duplicate source ids')
    validation_titles={tidy(d) for r in parts['validation'] if (p:=packet(r)) is not None for d,_ in p[1]}
    result={}
    for split,rows in parts.items():
        counts=Counter();x=[]
        for row in rows:
            state,detail=scope(row,validation_titles if split=='train' else set())
            counts[state]+=1
            if detail is not None:
                x.append(detail)
        good={k:sum(bool(r[k]) for r in x) for k in ('year_shaped','eligible_two_slots','lexical_two_support',
                    'lexical_strict_complete','zero_lexical_support','coverage_within_13')}
        result[split]=dict(rows=len(rows),outcomes=counts,details=good,
                           distinct_support_titles=len({d for r in x for d in r['support_titles']}),
                           max_sentences=max((r['context_sentences'] for r in x),default=0),
                           max_tokens=max((r['context_tokens'] for r in x),default=0),
                           candidate_sha256=sha256(json.dumps(sorted(r['question_id'] for r in x)).encode()).hexdigest())
    criteria=dict(train_candidates=120,train_nonyear=40,validation_candidates=30)
    tr,va=result['train'],result['validation']
    fit=tr['outcomes']['candidate']>=120 and tr['outcomes']['candidate']-tr['details']['year_shaped']>=40 and va['outcomes']['candidate']>=30
    return dict(result=result,criteria=criteria,admission='needs_semantic_review' if fit else 'insufficient_numeric_pilot',
                source_scope='deterministic service page sample, not entire dataset; cross-split title filter uses sampled validation titles only',
                source_pages=rec,cpu_seconds=process_time()-t)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args()
    atomic(a.out,audit(a.input))

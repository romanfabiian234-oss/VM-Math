"""Matched report-order views over original V34 TRAIN/dev, with exact gold lift."""
from collections import Counter
from itertools import combinations
from operator import add, mul, sub
import re

import vm_temporal_precedence_data_v34 as base

DIGIT=re.compile(r'[0-9]+')
SENTENCE=re.compile(r'(?<=\.) ')
OP={'+':add,'-':sub,'*':mul}


def _read_back(text,order,split,cue):
    narrative,dot,query=text.rpartition('. ')
    assert dot and not DIGIT.search(query)
    sentences=SENTENCE.split(narrative+'.')
    assert len(sentences) in (5,6) and not DIGIT.search(sentences[0])
    assert all(len(DIGIT.findall(s))==1 for s in sentences[1:])
    assert len(order)==4 and len(set(order))==4
    which={physical:rank for rank,physical in enumerate(order)}
    labels=[which.get(i) for i in range(len(sentences)-1)]
    for rank,pointer in enumerate(order):
        if rank>0:
            assert sentences[1+pointer].startswith(base.CUES[split][cue][rank-1])
        else:
            assert not any(sentences[1+pointer].startswith(f) for f in base.CUES[split][cue])
    return sentences[0],sentences[1:],labels,query


def _labels(parts,labels,depth,ops):
    vals=[int(DIGIT.search(s).group()) for s in parts]
    assert len(set(vals))==len(vals)
    order=[labels.index(k) for k in range(4)]
    plan=[order[0]]
    result=vals[order[0]]
    for op,i in zip(ops,order[1:depth+1],strict=True):
        plan.extend((op,i))
        result=OP[op](result,vals[i])
        assert 0<=result<=127
    rank={ordinal:j for j,ordinal in enumerate(order)}
    pairs=[[i,j,int(rank[i]<rank[j])] for i,j in combinations(sorted(order),2)]
    return order,plan,result,pairs


def _rows(seed,parents,split):
    original=(base.training_rows if split=='train' else base.development_rows)(seed,parents)
    out=[]; all_text=set()
    for n,(early,late) in enumerate(zip(original[::2],original[1::2],strict=True)):
        assert early['parent']==late['parent'] and (early['depth'],late['depth'])==(2,3)
        assert early['event_order']==late['event_order']
        cue=early['provenance']['cue_style']
        h,a,labels,q2=_read_back(early['text'],early['event_order'],split,cue)
        h3,a3,l3,q3=_read_back(late['text'],late['event_order'],split,cue)
        assert h==h3 and a==a3 and labels==l3
        old_event_slots=[i for i,x in enumerate(labels) if x is not None]
        old_events=[(a[i],labels[i]) for i in old_event_slots]
        # One complete 24-layout block uses a fixed 1/2/3 cyclic shift;
        # each mapping is a derangement and bijection on all physical orders.
        rotate=1+(n//24)%3
        replacement=old_events[rotate:]+old_events[:rotate]
        b=list(a); other=list(labels)
        for target,(sentence,k) in zip(old_event_slots,replacement,strict=True):
            b[target]=sentence
            other[target]=k
        assert all(labels[i]!=other[i] for i in old_event_slots)
        assert all(a[i]==b[i] and other[i] is None for i,x in enumerate(labels) if x is None)
        assert Counter(a)==Counter(b)
        assert Counter(re.sub(r'\s+',' ',x).strip().casefold() for x in a)==Counter(
            re.sub(r'\s+',' ',x).strip().casefold() for x in b)
        parent=f'temporal-v35-{split}-{seed}-{n:04d}'
        for view,(sentences,roles) in enumerate(((a,labels),(b,other))):
            report=[x for x in roles if x is not None]
            for src,query in ((early,q2),(late,q3)):
                depth=src['depth']
                order,plan,answer,pairs=_labels(sentences,roles,depth,src['plan'][1::2])
                assert answer==src['answer']
                # Chronological operands must be identical; only visible slots move.
                chronological=[int(DIGIT.search(sentences[i]).group()) for i in order]
                reference=[int(DIGIT.search(a[i]).group()) for i in src['event_order']]
                assert chronological==reference
                text=' '.join([h,*sentences,query])
                if view==0:
                    assert text==src['text'] and plan==src['plan'] and pairs==src['precedence_pairs']
                else:
                    assert text!=src['text'] and all(x!=y for x,y in zip(order,src['event_order'],strict=True))
                assert text not in all_text
                all_text.add(text)
                _,_,checked_roles,checked_query=_read_back(text,order,split,cue)
                assert checked_roles==roles and checked_query==query
                out.append(dict(src,id=f'{parent}-{view}-{depth}',parent=parent,text=text,
                                view=view,plan=plan,anchor_index=order[depth],
                                event_order=order,precedence_pairs=pairs,
                                provenance=dict(src['provenance'],v34_source_id=src['id'],
                                                augmented_report_layout=report,
                                                printed_event_order=[j-1 for j in report if j],
                                                distractor_pointer=roles.index(None) if None in roles else None,
                                                view_rotation=0 if view==0 else rotate)))
    assert len(out)==4*parents
    return out


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=54):
    return _rows(seed,parents,'dev')

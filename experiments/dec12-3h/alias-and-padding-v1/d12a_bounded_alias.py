"""Opt-in, abstaining, explicit-name specialist for archived V104/V97 weights.

This *deterministic* span repair is NOT a semantic parser. It requires an explicit
title-cased, repeatedly observed two-token group identity and a distinct title-cased
question reference linked in an unnumbered local span. It does not certify that
natural language states the relation; ambiguity or unsupported syntax must be
rejected upstream. No default VM-Math route is changed.
"""
from collections import Counter,defaultdict
from neural_transfer_story import TOKEN,tokenize
from neural_text_digit_selection_v99 import number_strings
from d12a_historical import frozen,answer
from train_neural_text_alias_twohop_v104 import score_row
import torch

NEG=frozenset(("no","not","nor","never","except","unless","exclude","excluding","ignore","reject","without","instead","formerly","previously","replaced","changed","switched","unlike","obsolete","incorrect","neither","wrong","cancelled","outside","disregard","opposite"))
BREAK=frozenset(('.','!','?',';'))
JOIN=frozenset(('and','whereas','but','while','yet','though','however','otherwise'))
def clauses(tokens):
    part=[]
    for w in list(tokens)+['.']:
        if w in BREAK or w.lower() in JOIN:
            if part:yield part
            part=[]
        else:part.append(w)

def named(t):
    return t.isalpha() and t[0].isupper()

def identities(span):
    return set((a.lower(),b.lower()) for a,b in zip(span,span[1:]) if named(a) and named(b))

def bind(prompt):
    lower,nums,_,q,_=tokenize(prompt); raw=TOKEN.findall(prompt)
    if lower!=[s.lower() for s in raw] or q==0 or len(nums)<4 or any(i>=q for i in nums):return None
    def negative(part):
        return bool({v.lower() for v in part}&NEG or any(t.lower().endswith(("n't","n’t")) for t in part))
    if negative(raw[q:]):return None
    if any(w in lower for w in ('/','-','%')):return None
    if any(raw[j] in ('.',',',':') and raw[j-1].isdigit() and raw[j+1].isdigit() for j in range(1,len(raw)-1)):return None
    facts=[];statements=[]
    for part in clauses(raw[:q]):
        k=sum(s.isdigit() for s in part)
        if k>1 or (k and negative(part)):return None
        if k==1:facts.append(identities(part))
        else:statements.append(part)
    if len(facts)!=len(nums):return None
    support=defaultdict(set)
    for i,items in enumerate(facts):
        for g in items:support[g].add(i)
    support={k:v for k,v in support.items() if 2<=len(v)<len(nums)}
    if len(support)<2:return None
    anchors={s.lower() for s in raw[q:] if named(s)}-{v for k in support for v in k}
    seen=[];answers=[];bindings=defaultdict(set)
    for part in statements:
        candidates=identities(part)&support.keys()
        if not candidates:continue
        if len(candidates)!=1 or negative(part):return None
        entity=next(iter(candidates))
        extra={s.lower() for s in part if named(s)}-{w for k in support for w in k}
        if not extra:continue
        seen.append(entity)
        for mark in extra:bindings[mark].add(entity)
        if extra&anchors:answers.append(entity)
    if len(set(seen))<2 or len(answers)!=1:return None
    if any(len(bindings[t])>1 for t in anchors):return None
    chosen=answers[0]
    if any(support[chosen]&support[alt] for alt in set(seen)-{chosen}):return None
    return sorted(support[chosen])

class AliasProbe:
    def __init__(self,seed=37):
        if seed not in (37,83):raise ValueError('unsupported comparator')
        self.language,self.comparator=frozen(seed)
    @torch.inference_mode()
    def __call__(self,prompt):
        eligible=bind(prompt)
        if eligible is None:return dict(status='abstain',answer_index=None,eligible_indices=[])
        intent=score_row(self.language,prompt)['intent']
        index=answer(self.comparator,number_strings(prompt),eligible,intent)
        return dict(status='candidate',answer_index=index,eligible_indices=eligible,intent=intent)


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser()
    p.add_argument('--prompt',required=True)
    p.add_argument('--seed',type=int,choices=(37,83),default=37)
    a=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(AliasProbe(a.seed)(a.prompt)))

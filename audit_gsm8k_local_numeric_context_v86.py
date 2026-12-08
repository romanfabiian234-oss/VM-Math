"""Local surface-feature census of pinned V79 TRAIN entities; no model."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH, TOKEN, training_rows

WORD=re.compile(r"[a-z]+(?:['’][a-z]+)?",re.I)
STOP=frozenset(('a','an','the','and','or','if','of','are','is','at','in','to','for','as','from','on','with','how','what','many','much','has','had','does','did','do','were','was','be','will','would','there','then','that','it','their','his','her'))


def words(sequence):
    return tuple(t.lower() for t in sequence if WORD.fullmatch(t) and t.lower() not in STOP)


def audit(source=SOURCE_PATH):
    rows=training_rows(source=source,limit=127,include_division=False)
    examples=[]
    stats=Counter()
    for r in rows:
        ts=[m[0] for m in TOKEN.finditer(r['prompt'])]
        q0=1+max((i for i,t in enumerate(ts[:-1]) if t in ('.','!','?')),default=-1)
        query=set(words(ts[q0:]))
        idx=r['numeric_token_indices']
        vals=[int(ts[i]) for i in idx]
        context=[(words(ts[max(0,i-3):i]),words(ts[i+1:i+4])) for i in idx]
        noun_proxy=[a[1][0] if a[1] else None for a in context]
        op=r['path'][0]
        assert op['left'][0]==op['right'][0]=='raw'
        target=(op['left'][1],op['right'][1])
        # Ordered first plan cannot be recovered from symmetric overlap; report
        # first-left hit and separate unordered pair membership only.
        target_set=frozenset(target)
        stats['rows']+=1
        if len(target_set)==1:stats['same_pointer_pair']+=1
        scored=[len(query.intersection((*l,*rr))) for l,rr in context]
        maxima=[i for i,v in enumerate(scored) if v==max(scored)]
        if len(maxima)==1:
            stats['lexical_unique_max_rows']+=1
            stats['lexical_unique_max_is_left']+=maxima[0]==target[0]
            stats['lexical_unique_max_is_either']+=maxima[0] in target_set
        eligible_pairs=list(combinations(range(len(idx)),2))
        joint=[scored[i]+scored[j] for i,j in eligible_pairs]
        best=[p for p,v in zip(eligible_pairs,joint,strict=True) if v==max(joint)]
        if len(best)==1:
            stats['lexical_unique_pair_rows']+=1
            stats['lexical_unique_pair_is_true']+=frozenset(best[0])==target_set
        rep=[(i,j) for i,j in eligible_pairs if vals[i]==vals[j]]
        stats['rows_with_same_value_candidates']+=bool(rep)
        for i,j in rep:
            stats['same_value_pairs']+=1
            stats['same_value_pairs_touch_true_first_operand']+=bool({i,j}&target_set)
            stats['same_value_different_3_token_context']+=context[i]!=context[j]
            stats['same_value_same_nonempty_right_word_proxy']+=noun_proxy[i] is not None and noun_proxy[i]==noun_proxy[j]
            stats['same_value_no_right_word_proxy_at_least_one']+=noun_proxy[i] is None or noun_proxy[j] is None
        stats['first_true_pair_same_nonempty_right_word_proxy']+=noun_proxy[target[0]] is not None and noun_proxy[target[0]]==noun_proxy[target[1]]
        stats['first_true_pair_identical_3_token_context']+=context[target[0]]==context[target[1]]
        stats['any_equal_3_token_context_candidate_pair']+=any(context[i]==context[j] for i,j in eligible_pairs)
        norm=' '.join(TOKEN.findall(re.sub(r'[0-9]+','N',r['prompt'].lower())))
        fold=int.from_bytes(sha256(norm.encode()).digest()[:8],'big')%6
        examples.append((fold,len(idx),target))
    for fold in range(6):
        left,pair=defaultdict(Counter),defaultdict(Counter)
        for f,width,(i,j) in examples:
            if f!=fold:
                left[width][i]+=1
                pair[width][tuple(sorted((i,j)))]+=1
        for f,w,(i,j) in examples:
            if f==fold:
                pick_l=min(left.get(w,{0:0}),key=lambda x:(-left.get(w,{0:0})[x],x))
                pick_p=min(pair.get(w,{(0,1):0}),key=lambda x:(-pair.get(w,{(0,1):0})[x],x))
                stats['width_only_left_matches']+=pick_l==i
                stats['width_only_either_matches']+=pick_l in (i,j)
                stats['width_only_unordered_pair_matches']+=pick_p==tuple(sorted((i,j)))
    return dict(scope='pinned_V79_TRAIN_only',numbers_scope='first calculator operation, not prior result',
                method='Lowercase non-stopword alphabetic terms within 3 actual raw tokens to each side; number-local right first retained word only approximates noun, no POS tags. Pair lexical symmetry does not resolve subtraction orientation.',
                stats=stats)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.source),sort_keys=True,indent=2)+'\n')

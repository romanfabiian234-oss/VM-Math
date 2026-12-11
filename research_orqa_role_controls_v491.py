"""No-fit context semantics controls for ORQA grouped by original case."""
import argparse,json,re,math
from pathlib import Path
from hashlib import sha256
from random import Random
from collections import defaultdict,Counter
from experiment_queue import atomic
from research_orqa_grouped_quarantine_v490 import read
from research_held_overlap_v480 import norm,ranking

STOP=set('a an to the is as of in by at with be and or if it s on this that are for from which what how should most can will all'.split())
def words(text):
    ww=norm(text,True);ww=[w for w in ww if w not in STOP and w!='<num>' and len(w)>1]
    return set(w[:-1] if w.endswith('s') and len(w)>=5 else w for w in ww)
def lex(q,o):
    count=len(q&o)
    return count/math.sqrt(max(1,len(o))*max(1,len(q)))

def answer(r,q,c):
    opts=[words(a) for a in r['OPTIONS']]
    return max(range(4),key=lambda i:(lex(q,opts[i])+(.65*lex(c,opts[i]) if c else 0),-i))

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--orqa',type=Path,required=True)
    cli.add_argument('--threads',type=int,required=True);args=cli.parse_args()
    D=read(args.orqa,'test');V=read(args.orqa,'validation')
    grouped=defaultdict(list)
    for r in D:
        if len({' '.join(q.split()).casefold() for q in r['OPTIONS']})==4:grouped[' '.join(r['CONTEXT'].split())].append(r)
    keys=list(grouped)
    held=list({' '.join(r['CONTEXT'].split()) for r in V})
    test_norm=[norm(k,True) for k in keys]
    flags={i for s,c,n,i,j in ranking(test_norm,[norm(v,True) for v in held]) if s>=.25 or (c>=.60 and n>=8)}
    K=sorted((keys[i] for i in range(len(keys)) if i not in flags),key=lambda k:(len(k)//80,sha256(k.encode()).digest()))
    assert len(K)==97 and flags and len(flags)==45
    out=defaultdict(lambda:defaultdict(list));types=defaultdict(lambda:defaultdict(list))
    for i,k in enumerate(K):
        rows=grouped[k]
        c=words(k)
        shifted=words(K[(i+1)%len(K)])
        for j,r in enumerate(rows):
            q=words(r['QUESTION']);other=words(rows[(j+1)%len(rows)]['QUESTION'])
            p={'first_position':0,
               'longest_option':max(range(4),key=lambda z:(len(r['OPTIONS'][z]),-z)),
               'question_only':answer(r,q,set()),'context_only':answer(r,set(),c),
               'question_plus_context':answer(r,q,c),'question_plus_shifted_context':answer(r,q,shifted),
               'same_context_wrong_question':answer(r,other,c)}
            for l,x in p.items():
                hit=int(x==r['TARGET_ANSWER'])
                out[l][i].append(hit);types[l][r['QUESTION_TYPE']].append(hit)
    N=sum(len(grouped[k]) for k in K)
    reports={}
    for name,z in out.items():
        assert sum(map(len,z.values()))==N
        reports[name]={'correct':sum(map(sum,z.values())),'rows':N,
         'macro_context_accuracy':sum(sum(q)/len(q) for q in z.values())/len(K),
         'complete_context_groups':sum(all(q) for q in z.values()),'groups':len(K),
         'by_author_question_type':{k:[sum(v),len(v)] for k,v in sorted(types[name].items())}}
    rng=Random(491)
    def improvement(a,b):
        delta=[sum(out[a][i])/len(out[a][i])-sum(out[b][i])/len(out[b][i]) for i in range(len(K))]
        d=sorted(sum(rng.choices(delta,k=len(K)))/len(K) for _ in range(3000))
        return [sum(delta)/len(K),d[75],d[2924]]
    raison=Counter(r['REASONING'].strip() for r in D)
    atomic(args.out,dict(route='same_context_role_negative_controls',clean_contexts=len(K),question_rows=N,baselines=reports,
       context_gain_vs_shifted_context=improvement('question_plus_context','question_plus_shifted_context'),
       extra_question_gain_vs_other_same_case=improvement('question_plus_context','same_context_wrong_question'),
       released_test_reasoning_available=(len(raison)>1),
       notes='Source-screened with no settings inferred from benchmark labels. Exact normalized context groups, not independent templates. Lexical baselines do not solve optimization. Context shift and wrong-question controls intentionally make input wrong.'))
if __name__=='__main__':main()

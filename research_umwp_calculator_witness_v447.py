"""Exact necessary arithmetic witnesses on already pinned UMWP/GSM source pairs."""
import argparse,collections,hashlib,json
from pathlib import Path
from research_umwp_answerability_v446 import words,SHA
from research_gsm_role_margin_v416 import screen,SHA as GSM_SHA,atomic_json
from research_gsm_semantic_equiv_v441 import run

def main():
    p=argparse.ArgumentParser()
    for k in ('source','admit','train','test','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    b=Path(a.source).read_bytes()
    assert hashlib.sha256(b).hexdigest()==SHA
    records={x['id']:x for x in map(json.loads,b.splitlines())}
    pa=json.loads(Path(a.admit).read_text())
    assert pa['dataset_sha256']==SHA
    official={}
    for label,path in [('train',a.train),('test',a.test)]:
        bf=Path(path).read_bytes()
        if hashlib.sha256(bf).hexdigest()!=GSM_SHA[label]:raise ValueError("bad GSM input")
        for r in map(json.loads,bf.splitlines()):
            k=words(r['question'])
            official.setdefault(k,[]).append((label,r))
    reasons=collections.Counter();out=[]
    for case in pa['pairs']:
        if case['source']!='GSM8K':continue
        par=records[case['parent_id']]
        text=words(par['question'])
        vv=official.get(text,[])
        if len(vv)!=1:reasons['parent_missing_or_duplicate']+=1;continue
        split,d=vv[0]
        q=screen(d)
        if q is None:reasons['not_strict_two_op_trace']+=1;continue
        _,plan,ns,ans=q
        if len(par['answer'])!=1 or par['answer'][0]!=ans:
            reasons['author_answer_mismatch']+=1;continue
        digit=case['digit'];token=case['number_token_index']
        assert text[token]==str(digit)
        if digit not in ns or ns.index(digit) not in plan[:3]:
            reasons['edited_number_not_canonical_plan_operand']+=1;continue
        spot=ns.index(digit)
        how=case['direction']
        if how=='strict_lower': choices=range(digit+1,digit+501)
        elif how=='inclusive_lower':choices=range(digit,digit+501)
        elif how=='strict_upper':choices=range(max(1,digit-500),digit)
        else:choices=range(max(1,digit-500),digit+1)
        witness=[]
        for count in choices:
            new=list(ns);new[spot]=count
            y=run(plan,new)
            if y is not None and y>=0 and (not witness or y!=witness[0][1]):
                witness.append((count,y))
            if len(witness)==2:break
        if len(witness)!=2:
            reasons['two_distinct_nonnegative_completions_missing_in_bound']+=1;continue
        out.append(dict(split=split,relation=how,parent_id=par['id'],edited_id=case['id'],
                        unedited_result=ans,witness=witness))
        reasons['arithmetic_witness_pair']+=1
    assert sum(reasons.values())==pa['by_source']['GSM8K']
    atomic_json(a.out,dict(route='umwp_bound_arithmetic_witness_admission',counts=dict(reasons),
        witnesses=out,limitation='Math of matched reference trace only; context may independently entail the old value or constrain the admissible values. Needs manual premise validation. Official training/test origin tracked; do not call unseen.'))
if __name__=='__main__':main()

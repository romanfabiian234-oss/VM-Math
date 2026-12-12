"""Run separately presealed v2 provenance/guard cases, without changing v1."""
from pathlib import Path
from collections import Counter
import argparse,datetime,hashlib,json
import d12xar_resolve_plan_v2 as R

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(spec):
    a={k:v for k,v in spec.items() if k!='evidence_spec'}
    a['rows']=tuple(tuple(v) for v in a['rows']);a['slots']=tuple(a['slots'])
    a['branches']=tuple((tag,tuple(tuple(p) for p in plans)) for tag,plans in a['branches'])
    if a.get('compare') is not None:a['compare']=tuple(a['compare'])
    e=spec['evidence_spec']
    if e is None:a['evidence']=None
    elif 'legacy' in e:
        slots,goal,branch,alphabet,budget,word=e['legacy'];a['evidence']=(tuple(slots),goal,branch,alphabet,budget,tuple(word))
    else:
        z=dict(e)
        if z['slots'] is not None:z['slots']=tuple(z['slots'])
        if z['compare'] is not None:z['compare']=tuple(z['compare'])
        if z['trials'] is not None:
            trials=[]
            for t in z['trials']:
                if t is None:trials.append(None);continue
                trials.append(R.Trial(None if t['rows'] is None else tuple(tuple(r) for r in t['rows']),t['branch'],t['response']))
            z['trials']=tuple(trials)
        a['evidence']=R.Evidence(**z)
    return a

def run():
    start=datetime.datetime.now(datetime.timezone.utc).isoformat();L=Path(__file__).resolve().parent
    p=L/'observed-world-cases.json'
    assert sha(p)=='63e81743ca937827ad48a0f2ef18a99b774411004e68dc37b1ec77dfaac1160a'
    assert sha(R.__file__)=='d9918ca56237867af662101cbb05ba9e293ab233eb896a546eedba6d2cf108e6'
    data=json.loads(p.read_bytes());records=[];counts=Counter()
    for case in data['cases']:
        result=R.solve(**bind(case['args']))
        passed=(result.status==case['expected_status'] and result.answer==case['expected_answer'] and (type(result.answer)is int if result.status=='solved' else result.answer is None))
        records.append(dict(id=case['id'],expected=case['expected_status'],observed=result.status,answer=result.answer,passed=passed))
        counts['cases']+=1;counts['passed']+=int(passed);counts[result.status]+=1
    return dict(route='independent_resolver_v2_provenance',source_sha=sha(__file__),start_utc=start,end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),fixture=sha(p),fixture_sealed_utc=data['sealed_utc'],source=sha(R.__file__),counts=dict(counts),all_presealed_pass=all(v['passed'] for v in records),records=records,limits=['All24 expected scenarios sealed before any v2 implementation/test read. The implementation may already have existed; no source exposure occurred before seal.','V1 remains separately verified. Bare words and off-guard fixed expression probes intentionally accepted under v1 are rejected under the stronger declared v2 provenance contract; no retrospective relabeling of v1.','External guard operands may change display units only with identical normalized values and axes. Same branch tag alone is insufficient if an external bound changed.','Attestation and recorded rows verify explicit scope and contradictions, not trusted measurement authenticity, natural-language meaning or source correctness.','No response generation by production resolver, source corpus, fit, new learned forecast or deployment.'])
if __name__=='__main__':
    check=run()
    assert check['all_presealed_pass'] and check['counts']['passed']==24
    print(json.dumps(check['counts'],sort_keys=True))

"""Frozen GSM-Symbolic audit: text-only predictions vs annotated calculator oracle."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter,process_time

from expression_eval import Unsupported,execute as calc,parse as calc_parse
from gsm8k_probe import gold_answer,labels,load_weights
from word_bridge import execute,keyword,parse,routes

REF='3b645c25d200bf950fb84e8cdcbfeccd91d6a8af'
ROOT='https://github.com/apple-aiml-research/ml-gsm-symbolic'
FILES={
    'main':('GSM_symbolic.jsonl',5000,'945055837b232bd9b56827b1e3a5aa019075f29e8ba4669d9a9df8b4439a291f'),
    'p1':('GSM_p1.jsonl',5000,'5478fe81b9cdc5d9447514ca68b0dfbb6cb01b7227fefadf143469b103b592ac'),
    'p2':('GSM_p2.jsonl',2500,'f7d6701619f824f4fedd0a914b1cfbc0fd31f61617887aa7fe318d018dda3f29')
}
TRACE=re.compile(r'<<([^<>\n]{1,250})>>')
NUMBER=re.compile(r'[+-]?(?:[0-9]{1,48}(?:\.[0-9]{1,32})?|\.[0-9]{1,32})')


def diagnostics(solution,gold,out):
    tags=TRACE.findall(solution.rpartition('####')[0])
    if not tags:
        out['missing_trace']+=1
        return
    last=None
    complete=True
    for term in tags:
        expr,sep,value=term.rpartition('=')
        expr=expr.strip().replace(',','')
        value=value.strip().replace(',','')
        out['annotated_steps']+=1
        if not sep or not NUMBER.fullmatch(value):
            out['unparsed_steps']+=1
            complete=False
            last=None
            continue
        try:
            last=calc(calc_parse(expr),Fraction)
        except (Unsupported,ArithmeticError,ValueError):
            out['unparsed_steps']+=1
            complete=False
            last=None
            continue
        eq=last==Fraction(value)
        out['correct_steps']+=eq
        out['mismatched_steps']+=not eq
        complete &= eq
    out['fully_checked_traces']+=complete
    out['last_embedded_expression_matches_final']+=last==gold
    out['fully_checked_and_last_matches_final']+=complete and last==gold


def score(data,steps):
    by_id=defaultdict(Counter)
    total=Counter(questions=0,correct=0,wrong=0,refused=0)
    for (template,gold,n,p),route in zip(data,steps,strict=True):
        pred=execute(route,n,p)
        status='refused' if pred is None else 'correct' if pred==gold else 'wrong'
        total['questions']+=1
        total[status]+=1
        by_id[template][status]+=1
    return dict(total)|dict(templates=len(by_id),
                            templates_any_correct=sum(v['correct']>0 for v in by_id.values()),
                            templates_all_correct=sum(v['correct']==50 for v in by_id.values()),
                            templates_any_wrong=sum(v['wrong']>0 for v in by_id.values()),
                            templates_all_refused=sum(v['refused']==50 for v in by_id.values()))


def run(data_root,out):
    start,cpu=perf_counter(),process_time()
    answer={}
    paths=sorted(Path('checkpoints').glob('words-*.npz'))
    if len(paths)!=6:
        raise ValueError('expected all six frozen checkpoints')
    for part,(file,n,checksum) in FILES.items():
        raw=(data_root/file).read_bytes()
        if sha256(raw).hexdigest()!=checksum:
            raise ValueError('wrong immutable data: '+file)
        data,texts,templates=[],[],Counter()
        seen=set()
        traces=Counter(annotated_steps=0,correct_steps=0,mismatched_steps=0,unparsed_steps=0,
                       fully_checked_traces=0,missing_trace=0,last_embedded_expression_matches_final=0,
                       fully_checked_and_last_matches_final=0)
        for line in raw.splitlines():
            r=json.loads(line)
            text=r['question']
            i,j=r['id'],r['instance']
            if (i,j) in seen:
                raise ValueError('duplicate template instance')
            seen.add((i,j))
            templates[i]+=1
            gold=gold_answer(r['answer'])
            _,ns,ps=parse(text)
            diagnostics(r['answer'],gold,traces)
            texts.append(text)
            data.append((i,gold,ns,ps))
        if len(data)!=n or not all(a==50 for a in templates.values()):
            raise ValueError('incomplete official panel')
        observed=score(data,[keyword(text) for text in texts])
        results={}
        for path in paths:
            meta,w,threshold=load_weights(path)
            z=labels(w,texts,meta['role'])
            results[path.name]=dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                    ungated=score(data,routes(z,0)),
                                    gated=score(data,routes(z,threshold)))
        answer[part]=dict(rows=n,file=file,data_sha256=checksum,
                          exactly_two_operands=sum(len(row[2])==2 for row in data),
                          keyword=observed,weights=results,trace_oracle=dict(traces))
    result=dict(source=ROOT,revision=REF,training='none, frozen inference only',panels=answer,
                 wall_s=perf_counter()-start,cpu_s=process_time()-cpu,
                 peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.data,a.out)

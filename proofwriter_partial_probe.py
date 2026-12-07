"""NatLang fragment extraction; compare provisional results with formal oracle."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

from proofwriter_formal import parse_fact,parse_rule
from proofwriter_partial import read_partial,scope
from proofwriter_probe import SELECTED,label


def normalize_rule(r):
    return frozenset(r.body),r.head


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    start,cpu=perf_counter(),process_time()
    results={}
    for repair in (False,True):
        report=Counter()
        digest=sha256()
        with (a.data/'natlang.jsonl').open('rb') as f:
            for raw in f:
                digest.update(raw)
                data=json.loads(raw)
                read=read_partial(data['theory'],repair=repair)
                facts={parse_fact(z['representation']) for z in data['triples'].values()}
                rules={normalize_rule(parse_rule(z['representation'])) for z in data['rules'].values()}
                report['theories']+=1
                report['sentences']+=read.total
                report['unread_sentences']+=read.unread
                report['extracted_atoms']+=len(read.facts)
                report['atoms_not_in_annotation']+=sum(x not in facts for x in read.facts)
                report['extracted_rules']+=len(read.rules)
                report['rules_not_in_annotation']+=sum(normalize_rule(x) not in rules for x in read.rules)
                for q in data['questions'].values():
                    report['questions']+=1
                    s=scope(read,q['question'])
                    actual=label(q['answer'])
                    report[s]+=1
                    if s in ('local-support','local-opposition'):
                        report['provisionals_aligned']+=actual==('proved' if s=='local-support' else 'refuted')
                        report['provisionals_wrong']+=actual!=('proved' if s=='local-support' else 'refuted')
        if digest.hexdigest()!=SELECTED['natlang']:
            raise ValueError('official bytes changed')
        results['filtered_lists' if repair else 'strict_fragment']=dict(report)
    a.out.write_text(json.dumps(dict(modes=results,sha256=SELECTED['natlang'],cpu_s=process_time()-cpu,
                              wall_s=perf_counter()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                              indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main()

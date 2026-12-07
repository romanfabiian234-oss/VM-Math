"""Surface candidate coverage for unary facts, before any learned judgment."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter,process_time

from proofwriter_formal import parse_fact
from proofwriter_probe import SELECTED

ATTRIBUTES=frozenset(('red','blue','green','white','black','brown','yellow','orange','gray',
  'grey','purple','pink','cold','hot','warm','kind','nice','round','rough','furry','young','old','big',
  'small','smart','bright','quiet','loud','happy','sad','gentle','good','bad','slow','quick','large',
  'huge','tiny','thin','thick','smooth','blueish','bluish','rougher','coldest'))
STOP={'the','all','every','a','an','some','someone','something','if','when','only','many','both','neither',
      'people','animals','this','that','it','he','she','his','her','they','their','being','as','those',
      'generally','despite','although','even','color','among','lots','several','when','i','you','a','who'}
WORD=re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[,.;!?]")
DIAGNOSTIC={'AttNonegNatLang-OWA-291'}


def tokens(text):
    return WORD.findall(text)


def candidates(text):
    words=tokens(text)
    names={w.lower() for w in words if w[:1].isupper() and w.lower() not in STOP|ATTRIBUTES}
    adjectives={w.lower() for w in words if w.lower() in ATTRIBUTES}
    return tuple(sorted((name,adj) for name in names for adj in adjectives))


def annotation_pairs(theory):
    by=defaultdict(set)
    for key,subject in theory['triples'].items():
        a=parse_fact(subject['representation'])
        if len(a.args)==1:
            sid=theory['mappings'].get(key)
            if sid not in theory['sentences']:
                raise ValueError('missing NatLang source sentence identifier')
            by[sid].add((a.args[0],a.pred,a.pos))
    return by


def panel(path):
    digest=sha256()
    with path.open('rb') as f:
        for raw in f:
            digest.update(raw)
            r=json.loads(raw)
            if r['id'] in DIAGNOSTIC:
                continue
            truths=annotation_pairs(r)
            for k,t in r['sentences'].items():
                if isinstance(t,str):
                    yield t,truths.get(k,set())
        if digest.hexdigest()!=SELECTED['natlang']:
            raise ValueError('official source bytes changed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    start,cpu=perf_counter(),process_time()
    out=Counter(sentences=0,rendered=0,exact_targets=0,targets_covered=0,pairs_proposed=0,
                proposed_pairs_correct=0,missing_name=0,missing_attribute=0,missing_both=0)
    for s,g in panel(a.source):
        c=set(candidates(s))
        gold={(n,ad) for n,ad,_ in g}
        words={w.lower() for w in tokens(s)}
        out['sentences']+=1
        out['rendered']+=bool(g)
        out['exact_targets']+=len(gold)
        out['targets_covered']+=len(gold&c)
        out['pairs_proposed']+=len(c)
        out['proposed_pairs_correct']+=len(gold&c)
        out['missing_name']+=sum(n not in words and j in words for n,j in gold)
        out['missing_attribute']+=sum(n in words and j not in words for n,j in gold)
        out['missing_both']+=sum(n not in words and j not in words for n,j in gold)
    a.out.write_text(json.dumps(dict(counts=out,sha256=SELECTED['natlang'],excluded=sorted(DIAGNOSTIC),
        cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main()

"""Audit explicit equations with rational, dimension-checked quantities."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter,process_time

from exact_units import Quantity, U, combine
from expression_eval import Unsupported,parse as parse_expression
from gsm_symbolic_probe import FILES,REF,ROOT

# Add independently defined standard units, not a guess at the meaning
# of arbitrary nouns. Coordinates follow the project's exact_units.
TABLE=dict(U)|{
 'inch':((0,0,1,0),Q(1,12)), 'yard':((0,0,1,0),Q(3)),
 'day':((0,1,0,0),Q(86400)), 'week':((0,1,0,0),Q(604800)),
}
ALIASES={'feet':'foot','inches':'inch','yards':'yard','miles':'mile',
         'dollars':'dollar','cents':'cent','seconds':'second','minutes':'minute',
         'hours':'hour','days':'day','weeks':'week','items':'item'}
UNIT=r'(?:'+'|'.join(sorted(set(TABLE)|set(ALIASES),key=len,reverse=True))+r')\b'
NUM=r'[0-9]{1,20}(?:\.[0-9]{1,12})?'
TOKEN=re.compile(rf'\s*(?:(?P<money>\$)?(?P<num>{NUM})(?P<suffix>%|\s+{UNIT}(?:\s*/\s*{UNIT})?)?|(?P<op>[+*()/\-]))',re.I)
DIMLESS=(0,0,0,0)


def unit(s):
    clean=s.lower().strip()
    if not clean:
        return DIMLESS,Q(1)
    if clean=='%':
        return DIMLESS,Q(1,100)
    name,sep,den=(x.strip() for x in clean.partition('/'))
    d,s=TABLE[ALIASES.get(name,name)]
    if sep:
        d2,s2=TABLE[ALIASES.get(den,den)]
        return tuple(a-b for a,b in zip(d,d2)),s/s2
    return d,s


def evaluate(text):
    src=text.strip()
    if not src or len(src)>180:
        raise Unsupported('input length')
    positions=[]
    syntax=[]
    used_unit=False
    end=0
    while end<len(src):
        t=TOKEN.match(src,end)
        if t is None:
            raise Unsupported('unknown syntax or units')
        if t['op']:
            syntax.append(t['op'])
        else:
            suffix=t['suffix'] or ''
            if t['money'] and suffix:
                raise Unsupported('double unit')
            if t['money']:
                suffix='dollar'
            d,s=unit(suffix)
            used_unit|=bool(suffix)
            positions.append(Quantity(Q(t['num'])*s,d))
            syntax.append(str(len(positions)))
        end=t.end()
    stack=[]
    for kind,term in parse_expression(' '.join(syntax)):
        if kind=='number':
            stack.append(positions[int(term)-1])
        elif kind=='unary':
            a=stack.pop()
            stack.append(a if term=='+' else Quantity(-a.value,a.dim))
        else:
            if term not in ('+','-','*','/'):
                raise Unsupported('only arithmetic')
            b,a=stack.pop(),stack.pop()
            q=combine(a,b,term)
            if max(q.value.numerator.bit_length(),q.value.denominator.bit_length())>512:
                raise Unsupported('quantity bound')
            stack.append(q)
    return stack[0],used_unit


def verify(line):
    line=line.rpartition(':')[-1].strip()
    if line.endswith('.'):
        line=line[:-1]
    if line.count('=')!=1:
        return 'unsupported'
    a,b=map(str.strip,line.split('=',1))
    try:
        lhs,u=evaluate(a)
        rhs,v=evaluate(b)
    except Unsupported as e:
        return 'dimension' if str(e)=='dimension_mismatch' else 'unsupported'
    except (ArithmeticError,ValueError,IndexError,KeyError):
        return 'unsupported'
    if not u and not v:
        return 'bare'
    if lhs.dim!=rhs.dim:
        return 'dimension'
    return 'exact' if lhs.value==rhs.value else 'numerical_mismatch'


def run(root,out):
    t,cpu=perf_counter(),process_time()
    d={}
    for k,(file,n,checksum) in FILES.items():
        raw=(root/file).read_bytes()
        if sha256(raw).hexdigest()!=checksum:
            raise ValueError('unexpected source bytes')
        counts=Counter(rows=0,rows_with_typed_evidence=0,rows_all_equations_exact_typed=0,
                       exact=0,numerical_mismatch=0,dimension=0,unsupported=0,bare=0)
        for line in raw.splitlines():
            text=json.loads(line)['answer'].rsplit('####',1)[0]
            equations=[verify(l) for l in text.splitlines() if '=' in l]
            counts['rows']+=1
            counts['rows_with_typed_evidence']+=any(x in ('exact','numerical_mismatch','dimension') for x in equations)
            counts['rows_all_equations_exact_typed']+=bool(equations) and all(x=='exact' for x in equations)
            counts.update(equations)
        if counts['rows']!=n:
            raise ValueError('wrong row count')
        d[k]=dict(counts)
    out.write_text(json.dumps(dict(panels=d,source=ROOT,revision=REF,cpu_s=process_time()-cpu,
                               wall_s=perf_counter()-t,
                               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                               indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.data,a.out)

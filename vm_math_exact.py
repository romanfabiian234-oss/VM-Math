"""Experimental local interface to exact, narrowly declared VM-Math solvers."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
import re
import sys

from affine_text import solve as affine_solve
from box_min_interface import run as box_run
from real_math_interface import signs as real_signs, extremes as real_extremes
from algebra_exact_interface import run as linear_run
from linear_observe_interface import run as observe_run
from narrative_interface import run as narrative_run
from delivery_probability import solve as delivery_solve
from expression_eval import Unsupported,execute,parse
from parcel_word import solve as parcel_solve
from percent_chain import solve as percent_solve
from pronto_certificate import build,check
from pronto_oxford import parse_ground
from pronto_sat import Cap,problem,prove
from proofwriter_owa import parse_query as open_query,parse_theory as open_theory
from proofwriter_why import explain as open_explain
from scanner_stories import solve as scanner_solve
from swap_probability import conditional,distribution


DOMAINS=('arithmetic','parcel-price','delivery-probability','scanner-expectation',
         'affine-balance','swap-origins','logic-proof','logic-owa','linear-observe','ledger-events','linear-exact','poly-region','poly-extrema','box-min','percent-chain')
MAX_INPUT=24_000
RATIONAL=re.compile(r'[+-]?[0-9]{1,25}(?:/[1-9][0-9]{0,24}|\.[0-9]{1,20})?')


def number(x):
    if (type(x) is int and abs(x).bit_length()<=88 or
            isinstance(x,str) and RATIONAL.fullmatch(x)):
        return Q(x)
    raise ValueError('bounded integer or exact rational string required')


def rational_text(x):
    return None if x is None else str(x)


def pairs(items):
    out={}
    for k,v in items:
        if k in out:
            raise ValueError('duplicate JSON keys')
        out[k]=v
    return out


def obj(text,needed,extra=()):
    x=json.loads(text,object_pairs_hook=pairs)
    if not isinstance(x,dict) or not set(needed)<=x.keys() or not x.keys()<=set(needed)|set(extra):
        raise ValueError('wrong JSON keys')
    return x


def solve(domain,text):
    if domain not in DOMAINS:
        raise ValueError('explicit supported domain required')
    unsupported={'domain':domain,'status':'unsupported','reason':'input does not match the declared domain'}
    if not isinstance(text,str) or len(text.encode())>MAX_INPUT:
        return unsupported
    try:
        if domain=='arithmetic':
            answer=execute(parse(text),Q)
            return dict(domain=domain,status='exact',value=str(answer))
        if domain=='parcel-price':
            a=parcel_solve(text)
            return dict(domain=domain,status=a.status,range_cents=list(a.cents) if a.cents is not None else None)
        if domain=='delivery-probability':
            a=delivery_solve(text)
            return dict(domain=domain,status=a.status,evidence=rational_text(a.evidence),
                        probability=rational_text(a.tail))
        if domain=='scanner-expectation':
            a=scanner_solve(text)
            return dict(domain=domain,status=a.status,evidence=rational_text(a.evidence),
                        expected_credits=rational_text(a.mean),variance=rational_text(a.variance))
        if domain=='ledger-events':
            x=obj(text,('mode','context','query'))
            return dict(domain=domain,**narrative_run(x))
        if domain=='percent-chain':
            x=obj(text,('amount','stages'),('known',))
            rows=x['stages']
            if not isinstance(rows,list) or not 1<=len(rows)<=32 or any(
                    not isinstance(r,list) or len(r)!=2 or not isinstance(r[1],str) for r in rows):
                raise ValueError('each stage is [signed percent, base]')
            r=percent_solve(tuple((number(a),b) for a,b in rows),number(x['amount']),
                            known=x.get('known','initial'),cap=256)
            return dict(domain=domain,status='unresolved' if r.status=='resource_bound' else r.status,
                        possible=[str(v) for v in r.values])
        if domain=='box-min':
            x=obj(text,('terms','box'),('constraints','squares','tolerance','budget'))
            return dict(domain=domain,**box_run(x,number))
        if domain=='poly-region':
            x=obj(text,('constraints',),('domain',))
            return dict(domain=domain,**real_signs(x,number))
        if domain=='poly-extrema':
            x=obj(text,('numerator','denominator','lo','hi'),('candidate','which'))
            return dict(domain=domain,**real_extremes(x,number))
        if domain=='linear-exact':
            x=obj(text,('variables','equations','goals'))
            return dict(domain=domain,**linear_run(x,number))
        if domain=='linear-observe':
            x=obj(text,('variables','unit','observations','target'),('known','bad_observations'))
            return dict(domain=domain,**observe_run(x,number))
        if domain=='logic-owa':
            x=obj(text,('context','query'))
            facts,rules=open_theory(x['context'],wide=True)
            target=open_query(x['query'],wide=True)
            status,cert=open_explain(facts,rules,target)
            return dict(domain=domain,status=status,semantics='open-world forward rules',
                        checked_proof=status in ('proved','refuted','inconsistent'),
                        proof_lengths=[len(y) for y in cert])
        if domain=='logic-proof':
            x=obj(text,('context','query'))
            verdict=prove(x['context'],x['query'],ground_parser=parse_ground)
            if verdict.status not in ('proved','refuted','inconsistent','undetermined'):
                return dict(domain=domain,status=verdict.status,reason=verdict.reasons,verified=False)
            premises,yes,no,n=problem(x['context'],x['query'],ground_parser=parse_ground)
            obligations={
                'proved':((premises,True),(premises+no,False)),
                'refuted':((premises,True),(premises+yes,False)),
                'undetermined':((premises+yes,True),(premises+no,True)),
                'inconsistent':((premises,False),),
            }[verdict.status]
            total=0
            for cnf,wanted in obligations:
                cert=build(cnf,n)
                if cert.satisfied!=wanted or not check(cnf,n,cert):
                    return dict(domain=domain,status='unresolved',verified=False,
                                reason='certificate did not match verdict')
                total+=cert.nodes
            return dict(domain=domain,status=verdict.status,verified=True,
                        proof_nodes=total,reason=verdict.reasons)
        if domain=='affine-balance':
            x=obj(text,('initial','events','query'),('subtract',))
            if (not isinstance(x['initial'],dict) or not isinstance(x['events'],list)
                or not isinstance(x['query'],str)
                or 'subtract' in x and not isinstance(x['subtract'],str)):
                return unsupported
            initial={k:number(v) for k,v in x['initial'].items()}
            a=affine_solve(initial,tuple(x['events']),query=x['query'],subtract=x.get('subtract'))
            return dict(domain=domain,status=a.status,minimum=rational_text(a.minimum),
                        maximum=rational_text(a.maximum),unit='credits')
        x=obj(text,('size','swaps','query'),('condition',))
        if (type(x['size']) is not int or not isinstance(x['swaps'],list)
            or len(x['swaps'])>5000 or not isinstance(x['query'],list)):
            return unsupported
        # Three positions are supported by the underlying engine, each a
        # distinct observed final slot. Probabilities are exact fractions.
        steps=[]
        for row in x['swaps']:
            if not isinstance(row,list) or len(row)!=3:
                return unsupported
            a,b,p=row
            steps.append((a,b,number(p)))
        dist=distribution(x['size'],steps,tuple(x['query']))
        condition=x.get('condition')
        if 'condition' in x:
            if (not isinstance(condition,dict) or set(condition)!={'index','origin'} or
                any(type(v) is not int for v in condition.values()) or
                not 0<=condition['origin']<x['size']):
                return unsupported
            status,weight,out=conditional(dist,condition['index'],condition['origin'])
        else:
            status=dist.status
            weight=Q(1) if status=='exact' else None
            out=dist.masses
        return dict(domain=domain,status=status,evidence=rational_text(weight),
                    outcomes=[{'origins':list(k),'probability':str(v)} for k,v in sorted(out.items())])
    except Cap:
        return dict(domain=domain,status='unresolved',reason='certificate budget exceeded')
    except (ValueError,Unsupported,TypeError,ArithmeticError,KeyError,IndexError,RecursionError):
        return unsupported


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--domain',choices=DOMAINS,required=True)
    p.add_argument('--input',type=Path,help='UTF-8 query file; omit to read stdin')
    a=p.parse_args(argv)
    try:
        if a.input:
            with a.input.open('rb') as f:
                raw=f.read(MAX_INPUT+1)
        else:
            raw=sys.stdin.buffer.read(MAX_INPUT+1)
        if len(raw)>MAX_INPUT:
            raise ValueError('input too long')
        r=solve(a.domain,raw.decode('utf-8'))
    except (OSError,ValueError,UnicodeError):
        r={'domain':a.domain,'status':'unsupported','reason':'invalid or unreadable UTF-8 input'}
    print(json.dumps(r,ensure_ascii=False,sort_keys=True))
    return int(r['status']=='unsupported')


if __name__=='__main__':
    raise SystemExit(main())

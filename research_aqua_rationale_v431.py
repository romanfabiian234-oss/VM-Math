"""Verify residuals of equations in five selected AQuA author explanations."""
import argparse, hashlib, json, re
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from research_aqua_scope_cert_v430 import SHA

def main():
    p=argparse.ArgumentParser()
    for k in ('source','cert','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    raw=a.source.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    src=[json.loads(l) for l in raw.splitlines()]
    c=json.loads(a.cert.read_text()); d={r['row']:r for r in c['rows']}
    text=lambda i:re.sub(r'\s+','',src[i]['rationale'].lower())
    number=lambda i,k:F(d[i][k])
    rows=[]
    def register(i,label,residual,**extra):
        rows.append(dict(row=i,cause=label,residual=str(residual),**extra))
    assert '0.78x-20=x/2+1.9' in text(1)
    q=number(1,'author_option_number')
    register(1,'arithmetic_precision_slip_in_correct_equation',q*F('.78')-20-q/2-F('1.90'),
        correct=str(number(1,'exact')),nearest_cent='78.21')
    assert '100*1.25=125' in text(20)
    q=number(20,'author_option_number')
    register(20,'selling_price_plus_profit_used_as_if_profit',25*q-3000,
        clear_difference='per_bag_profit_25_not_125',correct=str(number(20,'exact')))
    assert 'x/10+x/5=1' in text(139)
    q=number(139,'author_option_number')
    register(139,'arithmetic_error_in_correct_travel_time_equation',q/10+q/5-1,correct=str(number(139,'exact')))
    assert 'expenditureinamountissame' in text(162)
    witnesses=[{'new_income':120,'new_spending':s,'percentage':str(100*F(s,120))} for s in (70,84)]
    assert witnesses[0]['percentage']!=witnesses[1]['percentage'] and all(0<w['new_spending']<=120 for w in witnesses)
    register(162,'extra_assumption_not_present_in_question',F(0),feasible_witnesses=witnesses,
             zero_not_uniqueness=True)
    assert '300/7' in text(49) and 'approx' in text(49)
    delta=number(49,'author_option_number')-number(49,'exact')
    assert 0<delta<F(1,200)
    register(49,'compatible_rounding_positive_control',delta,exact=str(number(49,'exact')))
    atomic(a.out,dict(route='author_rationale_audit',n=len(rows),rows=rows))
if __name__=='__main__':main()

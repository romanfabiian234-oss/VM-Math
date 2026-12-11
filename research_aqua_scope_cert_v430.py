"""Manually selected AQuA denominator witnesses, exact checks and source-label audit only."""
import argparse, hashlib,json,re
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic as atomic_json

SHA='de41581881ef95c5588c44ddc701c77fd480839241dd422a0d181262af24520c'
# Each verifier substitutes the separately calculated candidate into the original relation.
def cases():
    return {
     1:('sequential_discount_plus_fixed_coupon',F('21.90')/F('.28'),lambda p:p*F('.78')-20==p/2+F('1.90'),(F('21.90')/F('.5'),)),
     4:('profit_on_cost',F(360)/F('1.20'),lambda p:p+F('.2')*p==360,(F(360)*F('.8'),)),
     8:('maximum_neither_with_overlap',F(200-max(90,70)),lambda p:p+len(set(range(90))|set(range(70)))==200,(F(40),)),
     20:('profit_explicitly_on_selling_price',F(3000)/(F('.25')*100),lambda n:100*F('.25')*n==3000,(F(150),)),
     25:('recover_cost_from_profit_then_add',20/F('.4')+20,lambda s:(s-20)*F('1.4')==s,(F(50),)),
     36:('difference_of_two_discounts',15/F('.02'),lambda p:p*F('.95')-p*F('.93')==15,(F(300),)),
     44:('intersection_relative_to_swim_members',24/F('.8'),lambda p:p-F('.2')*p==24,(F(44),)),
     49:('reverse_discount_new_base_percent',100*F(30,70),lambda p:70*(1+p/100)==100,(F(30),)),
     70:('reverse_discount_new_base_exact',100*F(20,80),lambda p:80*(1+p/100)==100,(F(20),)),
     139:('same_distance_out_and_back',1/(F(1,10)+F(1,5)),lambda d:d/10+d/5==1,(F(15,2),)),
     161:('replacement_mixture_total_invariant',F(2)/F('.7'),lambda r:7-F('.7')*r==3-F('.3')*r+r,(F(2),)),
     162:('increased_income_does_not_fix_new_spending',None,lambda p:p is None,(100*F(70,120),F(70))),
     189:('part_to_part_ratio_not_whole',F(3)*F(5,2),lambda c:c/5==F(3,2),(F(3,2),)),
     218:('weighted_two_group_mean',100*F(76-55,83-55),lambda p:(p*83+(100-p)*55)/100==76,(F(50),)),
     223:('two_discount_bases_are_different',100*(1-F('.8')**2),lambda d:(100-d)==80*F('.8'),(F(40),)),
     240:('compounded_principal_recovery',54080/F('1.04')**2,lambda p:p*F('1.04')**2==54080,(54080/F('1.08'),)),
    }
def option(o):
    x=re.sub(r'^[A-E]\)\s*','',o).strip()
    x=re.sub(r'^(?:Rs\.?\s*|\$\s*)','',x,flags=re.I).replace(',','').rstrip('%').strip()
    if not re.fullmatch(r'[0-9]+(?:[./][0-9]+)?',x):return None
    try:return F(x)
    except (ValueError,ZeroDivisionError):return None
def main():
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    raw=Path(a.source).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:raise ValueError('Unexpected AQuA test file')
    src=[json.loads(x) for x in raw.splitlines()]
    if len(src)!=254:raise ValueError('unexpected test length')
    rows=[]
    for i,(relation,y,check,alternate) in cases().items():
        assert check(y) and all(x!=y for x in alternate)
        q=src[i]; opts={o[0]:option(o) for o in q['options']}; author=opts[q['correct']]
        # At most standard half-unit at the precision actually printed for the chosen option.
        label_text=next(v for v in q['options'] if v[0]==q['correct'])
        decimal=re.search(r'\.(\d+)',label_text)
        tolerance=F(1,2*10**len(decimal[1])) if decimal else F(0)
        status='underdetermined' if y is None else 'exact' if author==y else (
          'compatible_rounding' if author is not None and 0<abs(author-y)<=tolerance else
          'correct_other_option' if y in opts.values() else 'no_correct_listed_numeric_option')
        rows.append(dict(row=i,relation=relation,status=status,exact=None if y is None else str(y),
            author_option_number=None if author is None else str(author),counterfactual_or_wrong=[str(x) for x in alternate],
            verified_relation=True))
    from collections import Counter
    atomic_json(Path(a.out),dict(route='external_certificate_scope',sample_method='purposive natural items, diagnostic only; no model scored',
        source_sha256=SHA,source_size=len(src),cases=len(rows),counts=dict(Counter(x['status'] for x in rows)),rows=rows))
if __name__=='__main__':main()

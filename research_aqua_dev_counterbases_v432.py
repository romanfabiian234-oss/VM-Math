"""Second official AQuA split: fixed denominator alternatives, not a model score."""
import argparse,collections,hashlib,json
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from research_aqua_scope_cert_v430 import option

SHA='4a52301d8a49ae0b286f8e697f9c5da1b109b247b825b47b4c6de34312dceec5'
def witnesses():
    # Each alternative corresponds to the named wrong base/control, not arbitrary noise.
    return {
        6:('apply_discount_before_equal_shares',F(1200)*F('.85')/5,F(1200,5)-F('.15')*1200,lambda x:x*5/F('.85')==1200),
        17:('percentage_of_respondents',45000*F('.30')*F('.80'),45000*(F('.30')-F('.20')),lambda x:x+45000*F('.3')*F('.2')==45000*F('.3')),
        19:('family_discount_applies_to_sale_price_then_compare_cost',F(100)*(44*F('.95')-40)/40,F(5),lambda x:40*(1+x/100)==44*F('.95')),
        20:('amount_per_book_is_fraction_of_price',F(216)/(8*F('.15')),F(216,8),lambda x:x*8*F('.15')==216),
        30:('both_discount_bases_same_list_price',F(19)-F(19)/F('.95')*F('.80'),F(19)*F('.15'),lambda x:(19-x)/F('.80')==19/F('.95')),
        43:('second_discount_on_first_reduced_price',100*(1-F(4896)/(6400*F('.9'))),F(100)*(1-F(4896,6400))-10,lambda x:6400*F('.9')*(1-x/100)==4896),
        46:('loss_ratio_relative_to_purchase_cost',100*(490-F('465.50'))/490,100*(490-F('465.50'))/F('465.50'),lambda x:490*(1-x/100)==F('465.50')),
        105:('second_shirt_discount_on_reduced_first_price',20*F('.85')*(1+F('.9')),20*(F('.85')+F('.9')),lambda x:x-20*F('.85')==20*F('.85')*F('.9')),
        127:('successive_discount_not_additive',250*F('.90')*F('.88'),250*(1-F('.10')-F('.12')),lambda x:x/F('.88')==250*F('.90')),
        146:('conservation_with_expanding_mixture_volume',3*(F('.10')-F('.05'))/(F('.20')-F('.10')),3*(F('.10')-F('.05'))/F('.20'),lambda x:3*F('.05')+x*F('.20')==(3+x)*F('.10')),
        162:('complement_only_within_roller_coaster_group',100*F('.50')*F('.80'),100*(F('.50')-F('.20')),lambda x:x+100*F('.50')*F('.20')==50),
        186:('active_males_fraction_of_all_eligible',53040/(F('.68')*F('.52')),53040/F('.68'),lambda x:x*F('.68')*F('.52')==53040),
    }
def main():
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    raw=a.source.read_bytes();assert hashlib.sha256(raw).hexdigest()==SHA
    items=[json.loads(l) for l in raw.splitlines()];assert len(items)==254
    rows=[]
    for i,(name,y,wrong,proof) in witnesses().items():
        assert proof(y) and not proof(wrong)
        r=items[i];opts={opt[0]:option(opt.removesuffix(' quarts')) for opt in r['options']}
        label=opts[r['correct']]
        rows.append(dict(row=i,relation=name,certified_answer=str(y),invalid_denominator_answer=str(wrong),
            official_value=str(label),label_matches=label==y,label_matches_wrong_denominator=label==wrong,
            sensible_option_present=y in opts.values()))
    atomic(a.out,dict(route='independent_split_curated_audit',rows=rows,n=len(rows),
        exact_author_labels=sum(x['label_matches'] for x in rows),
        official_matches_invalid_control=sum(x['label_matches_wrong_denominator'] for x in rows),
        correct_numeric_option_missing=sum(not x['sensible_option_present'] for x in rows),
        scope='manually selected development rows from official separate AQuA split; no model evaluation or fit, no prevalence estimate'))
if __name__=='__main__':main()

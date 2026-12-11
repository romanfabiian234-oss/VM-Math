"""Independent integer enumeration on percent-change scope; source IDs only."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from integer_acceptance_v436 import count_range

def check():
    bison_forward = count_range(550, '1/10', known_is_before=True, relation='exact')
    bison_exact = count_range(550, '-1/10', known_is_before=False, relation='exact')
    bison_rounded = count_range(550, '-1/10', known_is_before=False, relation='rounded', step='1/100')
    bonus = count_range(48, '3/10', known_is_before=True, relation='at_least')
    bonus_exact = count_range(48, '3/10', known_is_before=True, relation='exact')
    assert bison_forward == (605,605)
    assert bison_exact is None
    assert bison_rounded == (608,614)
    assert bonus == (63,None) and bonus_exact is None
    controls = 0
    for known in range(1,71):
        for change in map(F,('-3/5','-1/5','-1/10','0','1/10','1/2','3/4')):
            for direct in (True,False):
                for relation in ('exact','rounded','at_least'):
                    if relation == 'at_least' and not direct:
                        continue
                    got = count_range(known, change, known_is_before=direct, relation=relation, step=F(1,20))
                    matches = []
                    for unknown in range(1,200):
                        before, after = (known,unknown) if direct else (unknown,known)
                        # Independent cross-multiplied integer inequalities.
                        a,b = change.numerator,change.denominator
                        d = (after-before)*b-a*before
                        if (d == 0 if relation == 'exact' else d >= 0 if relation == 'at_least' else
                            -before*b <= 40*d < before*b):
                            matches.append(unknown)
                    expected = None if not matches else (matches[0],None if relation == 'at_least' else matches[-1])
                    assert got == expected, (known,change,direct,relation,got,expected)
                    controls += 1
    return {"route":"exact-typed-percent-check", "controls":controls,"source_checks":{
        "im_7_4_7_problem_3":{"forward":bison_forward,"reverse_exact":bison_exact,"reverse_if_whole_pct_rounded":bison_rounded},
        "im_105":{"threshold":bonus,"exact":bonus_exact}}}

if __name__ == '__main__':
    p=ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=check()
    atomic(args.out,result)
    print(result,flush=True)

from collections import defaultdict
from fractions import Fraction as F
import pytest
from audit_tat_evidence_v120 import assess,replay


def test_exact_arithmetic_and_order():
    assert replay('[(8,000 - 6,000) / 800] + 0.10') == (
        F(26,10),[F(8000),F(6000),F(800),F(1,10)],['Add','Div','Sub'])


@pytest.mark.parametrize('s',['1 ** 2 + 3','2 // 3 + 4','print(1)+2','1 / 0'])
def test_limits(s):
    with pytest.raises((ValueError,ZeroDivisionError)):
        replay(s)


def test_hybrid_requires_both_sources_and_unique_positions():
    q=dict(derivation='(40-20)/40',answer=50,scale='percent',
           answer_from='table-text',rel_paragraphs=['7'])
    ev=defaultdict(set,{F(40):{('table',1,2)},F(20):{('text','7',12)}})
    assert assess(q,ev)==('table-text',2)
    ev[F(40)].add(('table',2,1))
    with pytest.raises(ValueError,match='ambiguous_operand'):
        assess(q,ev)

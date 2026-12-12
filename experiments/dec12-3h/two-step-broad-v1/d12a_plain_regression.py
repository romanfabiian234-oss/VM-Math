"""Compare train literal admission and verify refusal boundaries using fixed synthetic cases only."""
from d12a_plain_integer import *
from collections import Counter,defaultdict
import hashlib,random
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rejected(s,group=True):
    try:normalize(s,grouped_thousands=group)
    except ValueError:return True
    return False
def fuzz():
    rng=random.Random(1410);stats=Counter();errors=Counter()
    bad=('.25','1 / 2','4 : 20','-$50','$.25','0000003','23 percent','10 ^ 3','<n>','4 000','2\x0brings',
      '-5','- 5','- $5','$-5','1/ 2','1 /2','2 + 4','13:30','3.40','01','1,2','1,23,445','1,,445',
      '1,000,000','-1,123','3e5','1.2e+3','1.2 x 10^3','2_000','0.001','one%','(.75)','00,001',
      '1, 000','22 per cent','-$ 3','1½','2\x003','1\x7f','2¾','8: 9','22/11/99','9.5%','0x2',
      '1,234.50','.0','+7','1,500x','< n >','+ $ 4','(-4)','($22)','5\t000')
    good=('3 boxes of 5 pears and 7 plums','12-year-old has 35 cats, 2 dogs','5, 8, 2, and 7',
      'It cost $45 and $30. She had $150.',"They’re 3 friends. All 3 share 4 apples.",'7 pairs cost $20. How much for 4 pairs?',
      '0 flowers, 2 days, 999999 hours.','1\npencil and 4 apples.','The cost is 25 cents for 2 and 39 cents for 3.')
    for idx,item in enumerate(bad):
        for s in ('Store '+item+' then 5 apples and 2 oranges.',item+' grows by 3 then 7.','A 2-hour trip to 4 places costs '+item+'.'):
            # "1, 000" is a malformed grouped number and not a valid unique integer list.
            if not rejected(s):errors[str(idx)]+=1
            stats['negative']+=1
    for item in good:
        prior=core.parse_extended(item)
        for group in (True,False):
            assert normalize(item,grouped_thousands=group)[1]==prior
            stats['positive']+=1
    for i in range(3000):
        ns=tuple(rng.randrange(0,1000000) for _ in range(rng.randrange(2,7)))
        fmt=lambda values:'Each bar has '+' and '.join(values)+' units. How many units?'
        plain=fmt(list(map(str,ns)));grouped=fmt([format(x,',') for x in ns])
        assert normalize(plain)[1][1]==ns and normalize(grouped,grouped_thousands=True)[1]==normalize(plain)[1]
        if plain!=grouped:assert rejected(grouped,False)
        stats['grouped_equivalents']+=1
        badform=plain.replace(str(ns[0]),'.'+str(ns[0]),1);assert rejected(badform)
        stats['decimal_mutation']+=1
    return stats,errors

if __name__=='__main__':
    if not __debug__:raise RuntimeError('run with assertions enabled')
    suites,errors=fuzz()
    if errors:raise AssertionError(errors)
    print(json.dumps(dict(suites=suites,errors=errors),sort_keys=True))

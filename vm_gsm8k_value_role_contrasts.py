"""Value-dependent two-step stories: matched words are insufficient for the plan."""
from collections import Counter
from operator import add, mul, sub
from random import Random
import re

FAMILIES = ('larger_surplus','smaller_dispatch','reserve_threshold','score_threshold','tray_rank','middle_opening')
KIND = {'larger_surplus':'pointer','smaller_dispatch':'pointer','reserve_threshold':'operator',
        'score_threshold':'operator','tray_rank':'pointer','middle_opening':'pointer'}
OP={'+':add,'-':sub,'*':mul}
MARK = re.compile(r'<([abcd])>')
DIGIT = re.compile(r'[0-9]+')
ITEMS={
    'train':('buttons','tiles','brass washers','carved beads','copper fittings','felt pads','hooks','spare lugs'),
    'dev':('silicone rings','counters','patches','panels','dowels'),
}
PLACES={
    'train':('craft booth','packing room','supply counter','garden shed','repair desk','sorting aisle'),
    'dev':('theater prop room','library worktable','mobile depot','fairground tent'),
}


def _spec(family,item,place,style,dev):
    if family=='larger_surplus':
        text=(f'At the {place}, there are <a> {item} on the cedar shelf and <b> on the pine shelf. '
              'The staff pair off pieces from opposite shelves and keep only the unmatched stock. '
              f'Then they bring in <c> more {item}. How many do they have now?' if dev else
              f'The {place} has <a> {item} in the first box and <b> in the second. '
              'They match the two lots item for item and put the matched stock away. '
              f'After that, a helper adds <c> {item} to what is left. What is the new count?')
    elif family=='smaller_dispatch':
        text=(f'Two crates at the {place} hold <a> and <b> {item}. '
              'The clerk works on the less full crate, sending out <c> from it. '
              f'Then both original crates are emptied into one basket. How many {item} go in the basket?' if dev else
              f'The {place} counts <a> {item} in the yellow sack and <b> in the blue sack. '
              'A customer takes <c> from the sack with fewer pieces. '
              'A worker then tips the untouched sack into what is left of the other sack. How many pieces are there altogether?')
    elif family=='reserve_threshold':
        text=(f'The {place} opens with <a> credits. A card calls for a transfer of <b> credits and the reserve envelope contains <c>. '
              'The card is a credit into the account if its amount is below the envelope count, and a debit otherwise. '
              'Once the card is posted, the entire envelope is paid into the account. What is the final balance?' if dev else
              f'The {place} opens a reward account with <a> points. Today’s ticket is worth <b> points and the reserve holds <c>. '
              'A ticket worth less than the reserve earns its value as a bonus; otherwise its value is charged as a penalty. '
              'After the ticket clears, they add all the reserve points. What is the closing score?')
    elif family=='score_threshold':
        text=(f'The {place} score starts at <a>. The value drawn from the jar is <b>, and the posted mark is <c>. '
              'Below the mark, the draw is a one-time bonus of its own value. Otherwise every current point is replaced by that many points. '
              'Finally, a fee of the posted mark is taken out. What is the final score?' if dev else
              f'The {place} score begins at <a> points. A draw comes up <b> while the cutoff card shows <c>. '
              'A draw below the card adds its value once; a draw at or above the card turns each existing point into that many points. '
              'Then the value on the card is taken as a fee. How many points remain?')
    elif family=='tray_rank':
        text=(f'The {place} placard shows <a> and <b>. The higher number gives the capacity of each rack and the lower number says how many racks are used. '
              f'Each rack has <c> positions closed for repairs and is otherwise filled with {item}. How many pieces are on the racks?' if dev else
              f'The {place} has two packing figures: <a> and <b>. They use the larger as the capacity of a tray and the smaller as the number of trays. '
              f'Each tray leaves <c> empty slots; every other slot gets one of the {item}. How many pieces are packed?')
    else:
        text=(f'The {place} log gives candidate amounts of <a>, <b>, and <c> points. '
              'The scorer starts on the middle amount, removes the smallest as a fee, and posts the largest as a bonus. '
              'What does the score show at the end?' if dev else
              f'The {place} posts three amounts: <a>, <b>, and <c> credits. '
              'They open on the middle value, then charge the lowest value and add the highest as a reward. What is the resulting balance?')
    if style%3==0:
        distractor=(f'A display card for an unrelated account shows <d>. ' if dev else
                    'An old sample ledger for a separate account shows <d>. ')
        text=distractor+text
    elif style%3==1:
        cut=text.rfind('. ')
        assert cut>=0
        distractor=(' The practice record, which is not used here, shows <d>.' if dev else
                    ' For comparison only, the separate training record shows <d>.')
        text=text[:cut+1]+distractor+text[cut+1:]
    return text


def _interpret(family,v):
    a,b,c=v[:3]
    high,low=(0,1) if a>b else (1,0)
    if family=='larger_surplus':
        p=(high,'-',low,'+',2); exact=abs(a-b)+c
    elif family=='smaller_dispatch':
        p=(low,'-',2,'+',high); exact=a+b-c
    elif family=='reserve_threshold':
        p=(0,'+' if b<c else '-',1,'+',2); exact=a+c+(b if b<c else -b)
    elif family=='score_threshold':
        p=(0,'+' if b<c else '*',1,'-',2); exact=(a+b if b<c else sum([a]*b))-c
    elif family=='tray_rank':
        p=(high,'-',2,'*',low); exact=sum([max(a,b)-c]*min(a,b))
    else:
        first,middle,last=sorted(range(3),key=lambda k:v[k])
        p=(middle,'-',first,'+',last); exact=sum((v[middle],v[last],-v[first]))
    i,o,j,q,k=p
    partial=OP[o](v[i],v[j]); final=OP[q](partial,v[k])
    assert final==exact
    return p,partial,final


def _render(template,domain_values,p):
    placeholders='abcd'
    order=[placeholders.index(m[1]) for m in MARK.finditer(template)]
    assert sorted(order[:])==list(range(len(domain_values)))
    text=MARK.sub(lambda m:str(domain_values[placeholders.index(m[1])]),template)
    decimals=list(DIGIT.finditer(text))
    values=[int(m.group()) for m in decimals]
    assert values==[domain_values[i] for i in order]
    i,o,j,q,k=p
    emitted=[order.index(i),o,order.index(j),q,order.index(k)]
    x,s,y,t,z=emitted
    return text,emitted,[(m.start(),m.end()) for m in decimals],OP[t](OP[s](values[x],values[y]),values[z])


def _rows(seed,parents,split):
    if type(parents) is not int or not 6<=parents<=540 or parents%6:
        raise ValueError('parents must be a multiple of 6 between 6 and 540')
    rng=Random(f'vm-value-dependent-role/v1/{split}/{seed}')
    rows=[];seen=set()
    for i in range(parents):
        family=FAMILIES[i%6]
        style=(i//6)%3
        for attempt in range(10000):
            template=_spec(family,rng.choice(ITEMS[split]),rng.choice(PLACES[split]),style,split=='dev')
            if family in ('score_threshold','tray_rank'):
                a,b,c=rng.sample(range(2,10),3)
                if family=='tray_rank':
                    c,a,b=sorted((a,b,c))
                    if rng.randrange(2): a,b=b,a
                swaps=(1,2) if family=='score_threshold' else (0,1)
            else:
                a,b,c=rng.sample(range(10,47),3)
                if family=='smaller_dispatch':
                    c,a,b=sorted((a,b,c))
                    if rng.randrange(2): a,b=b,a
                swaps=(1,2) if family=='reserve_threshold' else (0,1)
            v=[a,b,c]
            if '<d>' in template:
                v.append(rng.choice([x for x in range(10,61) if x not in v]))
            other=list(v)
            x,y=swaps;other[x],other[y]=other[y],other[x]
            cases=[]
            for nums in (v,other):
                plan,mid,answer=_interpret(family,nums)
                if not 0<=mid<=127 or not 1<=answer<=127:
                    break
                rendered,physical,spans,replayed=_render(template,nums,plan)
                assert replayed==answer
                cases.append(dict(text=rendered,plan=physical,answer=answer,status='unique',
                                  provenance={'source':'original_numeric_role_synthetic','value_role_kind':KIND[family],
                                              'physical_digit_spans':spans,'intermediate':mid}))
            if len(cases)!=2 or any(r['text'] in seen for r in cases):
                continue
            left,right=cases
            assert left['text']!=right['text'] and left['plan']!=right['plan']
            assert left['provenance']['physical_digit_spans']==right['provenance']['physical_digit_spans']
            assert DIGIT.sub('#',left['text'])==DIGIT.sub('#',right['text'])
            assert sorted(DIGIT.findall(left['text']))==sorted(DIGIT.findall(right['text']))
            assert (left['plan'][1::2]!=right['plan'][1::2])==(KIND[family]=='operator')
            assert (left['answer']!=right['answer'])==(KIND[family]=='operator')
            break
        else:
            raise RuntimeError('bounded value-role generation exhausted')
        parent=f'v29-value-role-{split}-{seed}-{i:04d}'
        if rng.randrange(2):
            cases.reverse()
        for j,row in enumerate(cases):
            seen.add(row['text'])
            rows.append(dict(id=f'{parent}-{j}',parent=parent,family=family,**row))
    assert len(rows)==len(seen)==2*parents
    assert Counter(r['family'] for r in rows)=={f:2*parents//6 for f in FAMILIES}
    return rows


def training_rows(seed,parents=216):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=36):
    return _rows(seed,parents,'dev')

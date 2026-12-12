"""Opt-in controlled counted-stock questions.

Closed event language, not an unrestricted English solver. Identifiers are
opaque names. Opening + noon change + afternoon change = closing. The
counterparty's initial inventory is unspecified; only the tracked account
has an inventory constraint. One of the four amounts is requested. The
other three quantities are positive distinct decimal integers in [1,999999].
The requested movement must be strictly positive; a balance may be zero.
"""
import re
from dataclasses import dataclass
OPEN,NOON,LATE,CLOSE=range(4)
TIMES=('at noon','in the afternoon')
TEMPLATES=(
 (OPEN,'H started the day with N U','how many U did H have at the start of the day'),
 (CLOSE,'H had N U at the end of the day','how many U did H have at the end of the day'),
 (OPEN,'before the trades H had N U','what was the original number of U held by H'),
 (CLOSE,'after both trades H had N U left','how many U remained with H after both trades'),
 (OPEN,'the opening balance for H was N U','how many U were in the opening balance for H'),
 (CLOSE,'the closing balance for H was N U','how many U were in the closing balance for H'),
 ('in','H got N more U','how many U did H get'),
 ('out','H gave away N U','how many U did H give away'),
 ('directed','A gave B N U','how many U did A give B'),
 ('directed','B received N U from A','how many U did B receive from A'),
 ('directed','A sent N U to B','how many U did A send to B'),
 ('directed','N U moved from A to B','how many U moved from A to B'),
 ('directed','B was handed N U by A','how many U was B handed by A'))
RESERVED={w for _,a,b in TEMPLATES for w in (a+' '+b).split()if w.islower()}|set('he she it we i her him you they them its their his one two three few some other unknown each every at noon in the afternoon'.split())
def grammar():
    banks=([],[])
    for cat,a,b in TEMPLATES:
        for ask,text in enumerate((a,b)):
            times=(None,)if type(cat)is int else TIMES
            for time in times:
                role=cat if time is None else NOON+TIMES.index(time)
                body=text if not time else (text+' '+time if ask else time+' '+text)
                pat=' '.join('(?P<N>[1-9][0-9]{0,5})'if w=='N'else '(?P<U>[a-z]{2,22}s)'if w=='U'else
                      f'(?P<{w}>[a-z]{{2,22}})'if w in ('A','B','H')else w for w in body.split())
                banks[ask].append((role,cat,re.compile(pat)))
    return banks
BANK=grammar()
@dataclass(frozen=True)
class Frame:
    # These fields are the only text input to the learned event scorer.
    tokens:tuple
    # Public controlled-grammar interpretation, not a latent learned parse.
    roles:tuple
    directions:tuple
    quantities:tuple
def parse(text):
    if type(text)is not str or not 1<=len(text)<=640 or not text.isascii():return None
    if not re.fullmatch('[a-zA-Z0-9 .]+[?]',text):return None
    parts=text.lower()[:-1].split('. ')
    if len(parts)!=4:return None
    events=[]
    for index,clause in enumerate(parts):
        matches=[(i,c,m.groupdict())for i,c,p in BANK[index==3]if (m:=p.fullmatch(clause))]
        # Reject reserved words in slot positions before uniqueness: 
        # otherwise "gave away" falsely admits a second parse where
        # "away" is a recipient name.
        matches=[z for z in matches if not set(z[2].values())&RESERVED]
        if len(matches)!=1:return None
        events.append(matches[0])
    roles=tuple(i for i,_,_ in events)
    if set(roles)!=set(range(4)):return None
    units={w['U']for _,_,w in events}
    owners={w['H']for i,c,w in events if 'H'in w}
    actors={w[j]for i,c,w in events for j in ('A','B','H')if j in w}
    if len(units)!=1 or len(owners)!=1 or len(actors)>2:return None
    if (actors|units)&RESERVED or actors&units:return None
    h=next(iter(owners));unit=next(iter(units))
    directions=[]
    for i,c,w in events:
        if c=='directed':
            if w['A']==w['B']or h not in (w['A'],w['B']):return None
            directions.append(1 if w['B']==h else -1)
        else:directions.append(1 if i==OPEN or c=='in'else -1)
    ns=tuple(int(w['N'])for i,c,w in events[:-1])
    if len(set(ns))!=3:return None
    def anon(w):
        if w.isdigit():return '<n>'
        if w==unit:return '<unit>'
        if w==h:return '<account>'
        if w in actors:return '<other>'
        return w
    tokens=tuple(tuple(anon(w)for w in clause.split())for clause in parts)
    return Frame(tokens,roles,tuple(directions),ns)
def coefficients(frame):
    return tuple(-w*frame.directions[-1]for w in frame.directions[:-1])
def feasible(frame):
    c=coefficients(frame)
    nums=frame.quantities
    answer=sum(x*y for x,y in zip(nums,c))
    full=dict(zip(frame.roles,(*nums,answer)))
    polarity=dict(zip(frame.roles,frame.directions))
    if min(full[OPEN],full[CLOSE])<0 or min(full[NOON],full[LATE])<=0:return None
    interim=full[OPEN]+polarity[NOON]*full[NOON]
    if interim<0 or interim+polarity[LATE]*full[LATE]!=full[CLOSE]:return None
    return answer
def solve(text):
    frame=parse(text)
    if frame is None:return None
    answer=feasible(frame)
    if answer is None:return None
    return dict(coefficients=coefficients(frame),answer=answer)


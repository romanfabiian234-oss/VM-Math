"""Narrower optional admission for the bounded named-extremum specialist.
Not a general parser: caller must establish that one extremal record is wanted
and that the explicit labels really denote the named groups. Identifies common
out-of-profile inputs, not every possible negation, contradiction or ambiguity.
Use the abstention as-is: do not auto-answer via another route on guard failure.
"""
import re
from d12a_bounded_alias import AliasProbe,bind,NEG
from neural_transfer_story import tokenize
from neural_text_digit_selection_v99 import number_strings,MAX_DIGIT_WIDTH

_EXTRA={'retired','invalid','canceled','void','discard','drop','omit','replacement',
  'discarded','expired','revoked','discontinued','earlier','denied','disabled','inactive',
  'percent','percentage','minus','negative','positive','approximate','approximately'}
_UNSUPPORTED={'sum','difference','mean','average','median','mode','range','product','ratio',
  'combined','count','second','third','both','or','either','several','all','except'}
_MIN={'smallest','lowest','minimum','min','fewest','least','shortest','lightest','smaller','lower'}
_MAX={'biggest','highest','largest','greatest','maximum','max','most','longest','heaviest','larger','higher'}

def check(prompt):
    if type(prompt)is not str or not 1<=len(prompt)<=2048:return None
    text=prompt.replace('’',"'")
    if not text.isascii() or re.search(r'[^A-Za-z0-9 \t\n.,;:!?\x27\x22]',text):return None
    if re.search(r'[A-Za-z]\d|\d[A-Za-z]|\.\d|\d\s*[:,.]\s*\d|\d\s+\d|\d\s*[\x27\x22]\s*\d',text):return None
    if any(len(i)>MAX_DIGIT_WIDTH or (len(i)>1 and i.startswith('0'))for i in re.findall('[0-9]+',text)):return None
    try:words,_,_,q,_=tokenize(prompt);digits=number_strings(prompt)
    except ValueError:return None
    if set(words)&{'percent','percentage','minus','negative','positive','approximate','approximately'}:return None
    # A detached negative statement referring to the requested alias, label
    # set or result may invalidate a previously positive mapping. Irrelevant
    # commentary about other objects is not by itself a cancellation.
    from d12a_bounded_alias import TOKEN,clauses,named
    raw=TOKEN.findall(prompt)
    refs=({t.lower()for t in raw[q:]if named(t)}-{'what','which','how','among','the','at','in','for'})|{'label','labels','aliases','alias','category','categories','records','readings'}
    for clause in clauses(raw[:q]):
        lower={t.lower()for t in clause}
        if lower&refs and (lower&(NEG|_EXTRA) or any(t.endswith(("n't","n’t"))for t in lower)):return None
    query=set(words[q:])
    if (query&_UNSUPPORTED)-{'count'} or ('how' in query and 'many' in query):return None
    # 'count the labels' and 'the greatest count' have different syntax.
    if 'count' in query and not query&(_MIN|_MAX):return None
    if query&_MIN and query&_MAX:return None
    eligible=bind(prompt)
    if not eligible or len({int(digits[i]) for i in eligible})!=len(eligible):return None
    return eligible

def declined():
    return dict(status='abstain',answer_index=None,eligible_indices=[])

class GuardedExtreme:
    def __init__(self,seed=37):
        self.probe=AliasProbe(seed)
    def __call__(self,prompt):
        ids=check(prompt)
        if ids is None:return declined()
        row=self.probe(prompt)
        if row.get('eligible_indices')!=ids or row.get('intent')not in (0,1):return declined()
        # Do not silently switch a learned direction. Decline if it conflicts
        # with an explicit unambiguous extremum cue in the question.
        words,_,_,q,_=tokenize(prompt)
        goal=set(words[q:])
        if (goal&_MIN and row['intent']!=0) or (goal&_MAX and row['intent']!=1):return declined()
        digits=number_strings(prompt)
        expected=(max if row['intent'] else min)(ids,key=lambda i:int(digits[i]))
        if row['answer_index']!=expected:return declined()
        return row

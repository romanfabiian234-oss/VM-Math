"""Opt-in repeated terminal question-mark canonicalization, not a language solver.

Collapses only a homogeneous final run of >=2 question marks, with ASCII
whitespace allowed between them. Does not change ellipses, mixed ?!, embedded
punctuation, words, numbers or signs. Input size is validated BEFORE shrinking.
Standard project entry points are not changed.
"""
import re
_RUN=re.compile(r'[.!?][.!? \t\r\n]*\Z')
def canonicalize(text):
 if type(text)is not str or not 1<=len(text)<=2048:raise ValueError('prompt length')
 m=_RUN.search(text)
 if m is None or '.'in m[0]or '!'in m[0]or m[0].count('?')<2:return text
 return text[:m.start()]+'?'
def predict(models,text,*,grouped_thousands=False,domain='integer',pooling='path'):
 from d12a_plain_integer import predict as base
 try:text=canonicalize(text)
 except ValueError as e:return dict(status='abstain',reason=str(e))
 return base(models,text,grouped_thousands=grouped_thousands,domain=domain,pooling=pooling)

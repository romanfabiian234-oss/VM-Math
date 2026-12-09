"""Frozen format-role checks under quotation and conditional clauses."""
import argparse,re
from hashlib import sha256
from fractions import Fraction
from pathlib import Path
import torch
from experiment_queue import atomic,read
from train_format_role_v145 import model,phrase

FORM=('a decimal ratio','a percentage')
MARK=re.compile(r'\b(a decimal ratio|a percentage)\b',re.I)
BOUND=re.compile(r'[.;!?]+\s*|,\s*(?:but\b|not\b)',re.I)
QUOTES=re.compile(r'"[^"\n]*"')
HYPOTHETICAL=re.compile(r'^\s*(?:if|suppose|provided|unless|imagine)\b',re.I)
# Authored before either frozen arm is run. These are not separately curated.
BASE=((4,17,'A technician accepted 4 of 17 sockets.'),
      (13,31,'Thirteen of the 31 participants stayed.'),
      (7,23,'A lab found seven positive results in twenty-three samples.'),
      (29,47,'The fundraiser sold 29 of 47 tickets.'))
PHRASES={
 'quote':(
 'The worksheet says "write the answer as {wrong}". Give your final result as {want}.',
 'One review quoted "I need {wrong}". Enter the result in {want}.',
 'Give your final result as {want}. My earlier email said "I need {wrong}".',
 ),
 'conditional':(
 'If an audit were requested, I would need {wrong}; give your final result as {want}.',
 'Give your final result as {want}; suppose someone else would need {wrong}.',
 'Unless this is an audit, use the requested format; give your final result as {want}. A rival would need {wrong}.',
 ),
 'direct':(
 'A note shows {wrong}; give your final result as {want}.',
 'Enter the result in {want}. Do not use {wrong}.',
 'Give your final result as {want}; the table displays {wrong}.',
 ),
 'active_quote':(
 'Give your final result in the format named here: "{want}"; do not use {wrong}.',
 'Enter the result as "{want}". Avoid {wrong}.',
 )
}
def mask_quotes(t):
    # Preserve a quoted value that is attached directly to the ongoing request.
    def replace(m):
        last=t[:m.start()].split('.')[-1]
        if re.search(r'(?:in the format named here:\s*|result as\s*)$',last,re.I):
            return ' '+m[0][1:-1]+' '
        return ' '*(m.end()-m.start())
    return QUOTES.sub(replace,t)
def mentions(text,gated):
    if gated:text=mask_quotes(text)
    found=[]
    for c in BOUND.split(text):
        if gated and HYPOTHETICAL.match(c):continue
        for m in MARK.finditer(c):
            found.append((c,FORM.index(m[0].casefold())))
    return found

def cohort():
    rows=[]
    for kind,forms in PHRASES.items():
        for n,d,lead in BASE:
            for clause in forms:
                for i in (0,1):
                    rows.append((kind,lead+' '+clause.format(want=FORM[i],wrong=FORM[1-i]),
                                 i,Fraction(n,d)*(100 if i else 1),Fraction(n,d)))
    return rows
def run(a):
    torch.set_num_threads(a.threads)
    p=cohort();results={}
    for seed in (37,83):
        root=a.state/f'v145-role-mention-{seed}';w=root/'weights.pt'
        if sha256(w.read_bytes()).hexdigest()!=read(root/'result.json')['weights_sha256']:raise ValueError('bad weight identity')
        net=model().eval();net.load_state_dict(torch.load(w,weights_only=True))
        for gated in (False,True):
            variants=[]
            with torch.inference_mode():
                for _,text,goal,target,fraction in p:
                    x=mentions(text,gated)
                    selection=x[net(torch.stack([phrase(q) for q,_ in x]))[:,0].argmax().item()][1] if x else -1
                    answer=(fraction*(100 if selection else 1)) if selection>=0 else None
                    variants.append((selection==goal,answer==target,selection==-1))
            group={}
            for kind in PHRASES:
                m=[v for row,v in zip(p,variants) if row[0]==kind]
                group[kind]=dict(answer=sum(z[1] for z in m),count=len(m),
                       paired=sum(z[1] and u[1] for z,u in zip(m[::2],m[1::2])),
                       refused=sum(z[2] for z in m))
            results[f'{"gated" if gated else "plain"}-{seed}']=group
    delta=min(sum(results[f'gated-{s}'][k]['paired']-results[f'plain-{s}'][k]['paired'] for k in ('quote','conditional')) for s in (37,83))
    active=min(results[f'gated-{s}']['active_quote']['answer']-results[f'plain-{s}']['active_quote']['answer'] for s in (37,83))
    atomic(a.out,dict(results=results,pairs=len(p)//2,min_scope_gain=delta,min_active_quote_delta=active,
      scope='new authored matched contexts; exact arithmetic given the correct operands, not full reasoning transfer'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);run(p.parse_args())

"""Frozen test: can existing role model handle an unannotated clause interface?"""
import argparse,re
from hashlib import sha256
from pathlib import Path
import torch
from experiment_queue import atomic,read
from train_format_role_v145 import model,phrase

CONTEXTS=('A test counted 17 successful outcomes out of 80.',
          'Twelve of 67 bulbs lit on the initial cycle.',
          'The survey found agreement among 48 of 70 readers.',
          'The ratio is twenty-one out of sixty.')
TEMPLATES=(
 'The old example used {other}, but give the final answer as {goal}.',
 'Give the result in {goal}; the appendix displays {other}.',
 'Omit {other}. The answer box accepts {goal}.',
 'The form does not want {other}; enter your final result in {goal}.',
 'The choice {other} is only an example; {goal} is what the answer box takes.',
 'Enter the result in {goal}, not {other}.',
)
U=('a decimal ratio','a percentage')
MARK=re.compile(r'\b(a decimal ratio|a percentage)\b',re.I)
# No gold clause or location passed to the model; punctuation/connectives only.
SPLIT=re.compile(r'(?:[.;!?]\s+|,\s+(?:but\b|not\b))',re.I)
def samples():
    for q in CONTEXTS:
        for f in TEMPLATES:
            for g in (0,1):
                yield q+' '+f.format(goal=U[g],other=U[1-g]),g
def derive(text):
    xs=[]
    for clause in SPLIT.split(text):
        ms=list(MARK.finditer(clause))
        if len(ms)!=1:continue
        xs.append((clause,U.index(ms[0].group().lower())))
    return xs
def main(a):
    torch.set_num_threads(a.threads); panel=list(samples()); result={}
    candidate=[derive(q) for q,_ in panel]
    for seed in (37,83):
        root=a.state/f'v145-role-mention-{seed}'; w=root/'weights.pt'
        if sha256(w.read_bytes()).hexdigest()!=read(root/'result.json')['weights_sha256']:raise ValueError('weights changed')
        net=model().eval();net.load_state_dict(torch.load(w,weights_only=True)); z=[]
        with torch.inference_mode():
            for x,(_,g) in zip(candidate,panel,strict=True):
                j=net(torch.stack([phrase(q) for q,_ in x]))[:,0].argmax().item() if x else None
                z.append(j is not None and x[j][1]==g)
        result[str(seed)]=dict(right=sum(z),both=sum(x and y for x,y in zip(z[::2],z[1::2])))
    atomic(a.out,dict(results=result,pairs=len(panel)//2,
       all_mentions_visible_on=sum(len(p)==2 for p in candidate),
       scope='new authored clauses, incomplete fixed tokenizer, frozen V145, not external corroboration'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);main(p.parse_args())

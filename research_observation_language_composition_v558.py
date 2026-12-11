"""Paired learned direct and typed policy decisions on original controlled language."""
import argparse,itertools,re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic
from research_single_action_greedy_policy_v557 import greedy

OBS=(
 ('the operator knows its exact time beforehand','the exact time is announced at tick zero',
  'the advance notice gives the exact time','the planner is told the exact time at the outset',
  'before any action, a notice identifies the exact arrival tick','the planner can read the exact arrival tick in advance'),
 ('the event is seen as it happens','its signal arrives immediately',
  'the planner sees it on the arrival tick','the operator sees its arrival right away',
  'there is no delay in the signal','the time is revealed on the very tick of arrival'),
 ('the event is seen one tick after it happens','its signal arrives one tick later',
  'the planner sees it one tick after arrival','the operator gets the alert with one tick of delay',
  'the signal is delayed by exactly one tick','the time is revealed on the next tick'),
 ('the event is seen two ticks after it happens','its signal arrives two ticks later',
  'the planner sees it two ticks after arrival','the operator gets the alert with two ticks of delay',
  'the signal is delayed by exactly two ticks','the time is revealed two ticks after arrival'),
 ('the event is never seen','its signal is unavailable',
  'the planner gets no information about its time','the operator receives no alert',
  'no signal ever supplies its arrival time','its exact time never becomes known during the planning window'))
RULE=(
 ('act exactly one tick earlier','act one tick before it occurs',
  'the action must precede arrival by one tick','do the action exactly one tick before it',
  'the act must be one tick before arrival, not on arrival','a gap of one tick is required with action first'),
 ('act on the same tick','act as it arrives',
  'the action must coincide with arrival','do the action on the arrival tick itself',
  'a zero gap is required','the action and event are assigned the same tick'),
 ('act exactly one tick later','act one tick after it occurs',
  'the action must follow arrival by one tick','do the action exactly one tick after it',
  'wait precisely one tick from arrival before acting','the required gap is one tick with arrival first'),
 ('act exactly two ticks later','act two ticks after it occurs',
  'the action must follow arrival by two ticks','do the action exactly two ticks after it',
  'wait precisely two ticks from arrival before acting','the required gap is two ticks with arrival first'),
 ('act no earlier than arrival and no later than one tick afterward','act at arrival or one tick later',
  'the allowable action ticks are arrival and its immediate successor','do the action during arrival or on the next tick',
  'at most one tick may pass after arrival, and the action cannot precede it','the act may coincide with arrival or follow by one tick'),
 ('act no earlier than arrival and no later than two ticks afterward','act at arrival or up to two ticks later',
  'the allowable action begins at arrival and ends two ticks later','do the action during arrival or in the next two ticks',
  'at most two ticks may pass after arrival, and the action cannot precede it','the action window extends from arrival through two ticks after the event'))
BOUNDS=[(-1,-1),(0,0),(1,1),(2,2),(0,1),(0,2)]
WORLD=((2,3),(2,4),(2,3,4),(3,4),(3,5),(2,5),(4,5),(4,6),(3,4,5))
QUERY="Can one plan guarantee the rule with only the information available at the time?"
TRFORMS=[
 'The target may arrive at ticks {w}. {o}. The rule is: {r}. {q}',
 'Rule: {r}. Target possibilities are ticks {w}. {o}. {q}',
 'For the target, {o}. Arrival could be at ticks {w}. The requirement: {r}. {q}',
 'Timing possibilities for the target: {w}. Requirement: {r}. Signal information: {o}. {q}']
TESTFORMS=[
 'Planning question: {q} Possible target times are {w}. For the target, {o}. The rule to meet is {r}.',
 'An obligation says {r}. The possible times of the target are {w}. Regarding that target, {o}. {q}']
DIS=['The indicator is separate and unrelated.','A timer for a different event is always visible.','Ignore the known time of a different practice event.']
@lru_cache(None)
def truth(w,o,r):
    B=BOUNDS[r];D=[{(t,) for t in range(9) if B[0]<=t-i<=B[1]} for i in w]
    if o==0:return all(D)
    if o==4:return bool(set.intersection(*D))
    return greedy([(i,) for i in w],8,D,o-1)[0] is not None

def panel(ids,worlds,forms,add):
    Z=[]
    for t,i,j,w,F in itertools.product(ids,range(5),range(6),worlds,forms):
        fmt=F.format(w=' '.join(map(str,w)),o=OBS[i][t],r=RULE[j][t],q=QUERY)
        if add:
            pre=DIS[(i+j+t)%len(DIS)];fmt=pre+' '+fmt if t%2 else fmt+' '+pre
        words=tuple(re.findall(r'\w+',fmt.lower()))
        Z.append((words,i,j,w,int(truth(w,i,j)),(w,t,F)))
    return Z

def batch(Z,ix,V):
    a=[Z[i] for i in ix];l=max(len(x[0]) for x in a)
    x=torch.tensor([[V.get(t,1) for t in s]+[0]*(l-len(s)) for s,*_ in a])
    y=torch.tensor([[o,r,d] for s,o,r,w,d,k in a])
    return x,y,a

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.e=nn.Embedding(n,24,padding_idx=0);self.g=nn.GRU(24,32,bidirectional=True,batch_first=True)
        self.att=nn.Linear(64,3)
        self.out=nn.ModuleList((nn.Linear(64,5),nn.Linear(64,6),nn.Linear(64,2)))
    def forward(self,x):
        y,_=self.g(self.e(x));A=self.att(y).masked_fill((x==0)[:,:,None],-1e5).softmax(1)
        H=torch.einsum('blj,blh->bjh',A,y)
        return [out(H[:,j,:]) for j,out in enumerate(self.out)]

def evaluate(m,Z,V,typed):
    C=Counter();groups={}
    with torch.inference_mode():
        for i in range(0,len(Z),64):
            x,y,rr=batch(Z,range(i,min(len(Z),i+64)),V)
            gp=list(zip(*(z.argmax(1).tolist() for z in m(x))))
            for (o,r,a),(_,q,s,w,answer,group) in zip(gp,rr):
                pred=truth(w,o,r) if typed else a
                C['examples']+=1
                C['answer_hits']+=pred==answer;C['constant_yes_hits']+=answer
                C['correct_observability']+=o==q;C['correct_window_semantics']+=r==s
                C['exact_typed_binding']+=o==q and r==s
                groups[group]=groups.get(group,True) and pred==answer
    C['complete_crossed_groups']=sum(groups.values());C['crossed_groups']=len(groups)
    return dict(C)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    # Fold out complete tuple lengths / schedules; retain all 30 semantic crossings per group.
    T=panel(range(4),WORLD[:5],TRFORMS,False)
    V={t:i+2 for i,t in enumerate(sorted({t for row,*_ in T for t in row}))}
    P={'unseen_worlds_seen_wording':panel(range(2),WORLD[5:],TRFORMS[:2],False),
       'held_wording_and_positions':panel(range(4,6),WORLD[5:],TESTFORMS,False),
       'held_wording_with_distractor':panel(range(4,6),WORLD[5:],TESTFORMS,True)}
    g=Random(a.seed)
    M={'direct':Net(len(V)+2),'typed':Net(len(V)+2)};M['typed'].load_state_dict(M['direct'].state_dict())
    O={k:torch.optim.AdamW(m.parameters(),lr=.002) for k,m in M.items()}
    for n in range(1150):
        x,y,_=batch(T,g.sample(range(len(T)),40),V)
        for k,m in M.items():
            O[k].zero_grad(set_to_none=True);pred=m(x)
            loss=F.cross_entropy(pred[2],y[:,2]) if k=='direct' else sum(F.cross_entropy(pred[z],y[:,z]) for z in (0,1))
            loss.backward();O[k].step()
    res={p:{k:evaluate(m.eval(),rows,V,k=='typed') for k,m in M.items()} for p,rows in P.items()}
    atomic(a.out,dict(route='observation_quantifier_language_composition',seed=a.seed,steps=1150,results=res,
      limits='Own controlled English, no external prose or real world factors. Same fixed decision question for all rows. Typed path is supplied true set of arrival times to its executor, so improvement can isolate schedule semantics rather than test end-to-end numeric extraction. Each group has all 30 crossed rule/observation alternatives. Direct predicts feasibility, not bindings.'))
if __name__=='__main__':main()

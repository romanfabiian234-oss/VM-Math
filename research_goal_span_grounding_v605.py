"""Matched scratch fits: identify the active request rather than a role mentioned in context."""
import argparse,itertools,re
from pathlib import Path
from collections import Counter
from random import Random
import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic
ROLE=('local_graph','exact_formula','derivative_value','linear_derivative_system','approximation','shortest_distance','sharp_radius','global_uniqueness')
P=(
 ('show local existence of the graph','prove that a differentiable branch exists near the initial point','justify a locally smooth solution branch','verify there is a local graph'),
 ('write a closed formula for the selected solution','give an explicit expression for the branch','state a formula for the unknown function','solve explicitly for the selected output'),
 ('compute the derivative at the base point','evaluate the slope at the specified point','calculate the derivative value at the marked point','give the numerical value of the derivative there'),
 ('write the linear system that determines the derivative','form the derivative equations without solving them','state the matrix equation for the derivative','set up the linear derivative problem only'),
 ('estimate the output using the tangent approximation','give a first-order numerical approximation','approximate the value using the tangent information','report the estimated output rather than an exact root'),
 ('determine the shortest distance between the sets','find the least separation between the two curves','compute the global minimum distance','give the distance at the nearest pair'),
 ('find the largest guaranteed radius','determine the sharp radius around the base point','calculate the biggest interval radius that works','state the maximum admissible neighborhood radius'),
 ('decide whether the relation has a unique global graph','show whether one branch describes the entire relation','determine global uniqueness of the solution curve','without restricting to a neighborhood, decide if the graph is unique'))
H=(
 ('establish existence of the branch nearby','guarantee a graph on a sufficiently small interval'),
 ('give the actual function on that branch','what is the formula defining the output itself'),
 ('what number is the local rate at the reference point','at the nominated point, what is the slope'),
 ('specify which simultaneous linear equations the rate must satisfy, leaving them unsolved','give the equation a solver would use to obtain the rate vector'),
 ('use a linearization to estimate the new value','give the predicted value from the first order model'),
 ('how close can these two sets come','what distance is attained by a closest pair'),
 ('how far can the neighborhood extend on both sides','what is the sharp possible reach of this interval'),
 ('can one function describe every solution without removing any branches','is the entire relation the graph of a single function'))
FITS=[("A separate note discusses whether we should {d}. The current task is:","{q}."),
 ("{q}.","A previous section had asked students to {d}."),
 ("Earlier work considered the request to {d}. Here, please","{q}."),
 ("Here, please {q}.","Do not confuse it with the earlier task to {d}.")]
TEST=[("The discussion about how to {d} is only background. For this step,","{q}."),
 ("For this step, {q}.","The remark about how to {d} describes the previous question, not this one."),
 ("In the earlier exercise, someone asked us to {d}. Our actual objective:","{q}."),
 ("Focus on the following request: {q}.","A side remark asks how one might {d}, but it is outside the task.")]
DEEP=[("A colleague asks whether to {d}, but entertains a related question:","{q}."),
 ("{q}.","One might be tempted to {d} instead. That would answer a different question.")]
def words(s):return tuple(re.findall(r'\w+',s.lower()))
def panel(seed,n,mode):
    r=Random(seed);rows=[]
    for i in range(n):
        form=r.choice(FITS if mode=='train' else TEST if mode in ('structural','lexical') else DEEP)
        noise=r.randrange(len(ROLE)); bank=P if mode!='lexical' else H
        d=r.choice(P[noise])
        for k in range(len(ROLE)):
            q=r.choice(bank[k]);before,after=[words(part.format(d=d,q=q)) for part in form]
            w=before+after
            if '{q}' in form[0]:
                start=len(words(form[0].split('{q}')[0].format(d=d)))
            else:start=len(before)+len(words(form[1].split('{q}')[0].format(d=d)))
            end=start+len(words(q));assert w[start:end]==words(q)
            rows.append((w,k,start,end,i,noise))
    return rows
def batch(rows,ids,V):
    X=[rows[i] for i in ids];L=max(len(a[0]) for a in X)
    t=torch.tensor([[V.get(k,1) for k in w]+[0]*(L-len(w)) for w,*_ in X])
    M=torch.tensor([[a<=j<b for j in range(L)]for w,y,a,b,i,d in X])
    Y=torch.tensor([y for w,y,a,b,i,d in X]);return t,Y,M,X

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.e=nn.Embedding(n,26,padding_idx=0);self.r=nn.GRU(26,34,bidirectional=True,batch_first=True)
        self.att=nn.Linear(68,1);self.out=nn.Linear(68,len(ROLE))
    def forward(self,t):
        z,_=self.r(self.e(t))
        A=self.att(z).squeeze(-1).masked_fill(t==0,-1e5)
        p=(A.softmax(1)[:,:,None]*z).sum(1)
        return self.out(p),A
def metrics(m,E,V):
    out=Counter();groups={}
    m.eval()
    with torch.inference_mode():
        for j in range(0,len(E),100):
            x,y,A,rows=batch(E,range(j,min(j+100,len(E))),V);z,p=m(x)
            pred=z.argmax(1).tolist();pos=p.argmax(1).tolist()
            for a,b,(_,k,l,h,r,d) in zip(pred,pos,rows):
                out['rows']+=1;out['exact_roles']+=a==k;out['attention_peak_on_goal']+=l<=b<h
                out['chose_distracting_role']+=a==d and a!=k
                groups[r]=groups.get(r,True) and a==k
    out['complete_roots']=sum(groups.values());out['roots']=len(groups)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    T=panel(605093,400,'train')
    V={w:i+2 for i,w in enumerate(sorted({w for row,*_ in T for w in row}))}
    E={m:panel(289+q,80,m) for q,m in enumerate(('structural','lexical','hard_distractor'))}
    g=Random(a.seed);M={'answer_only':Net(len(V)+2),'goal_span_aux':Net(len(V)+2)}
    M['goal_span_aux'].load_state_dict(M['answer_only'].state_dict())
    O={k:torch.optim.AdamW(m.parameters(),lr=.002) for k,m in M.items()}
    for n in range(1250):
        x,y,where,_=batch(T,g.sample(range(len(T)),40),V)
        for k,m in M.items():
            O[k].zero_grad(set_to_none=True);z,s=m(x)
            l=F.cross_entropy(z,y)
            if k=='goal_span_aux':l=l+.4*(-torch.logsumexp(s.masked_fill(~where,-1e5),1)+torch.logsumexp(s,1)).mean()
            l.backward();O[k].step()
    S={k:{q:metrics(m,rows,V) for q,m in M.items()} for k,rows in E.items()}
    # Keep only private weights. There is no externally supplied pickle input.
    model=a.out.with_suffix('.pt')
    tmp=model.with_suffix('.pt.tmp')
    torch.save(dict(vocab=V,role=ROLE,arms={k:m.state_dict() for k,m in M.items()}),tmp);tmp.replace(model)
    atomic(a.out,dict(route='learned_goal_span_grounding',seed=a.seed,steps=1250,scores=S,
       contract='All fit and these stress panels are originally authored, no reused textbook text. Same initialization, batches and architecture; auxiliary role evidence is used only in training. Each complete root has all 8 target changes with shared distractor, not 8 independent roots. Attention location is diagnostic, not a proof of linguistic correctness. Held human source evaluation separate.'))
if __name__=='__main__':main()

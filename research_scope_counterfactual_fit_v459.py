"""Matched fact+goal routing diagnostic, with controlled synthetic families and natural holdout."""
import argparse,collections,hashlib,json,random,math,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from research_umwp_author_witness_v448 import data
from research_umwp_answerability_v446 import SHA,words,positions
from research_gsm_role_margin_v416 import atomic_json,journal

# Synthetic language families authored for this diagnostic, not paraphrases of
# an evaluation repository. Each set receives the same relation/goal schema.
DOMAINS=('panels','labels','rivets','cabinets','sockets','rollers','samples','mats','binders','bolts')
STYLES=(
 ("The stock report requires at least {lo} {n}. The log permits at most {hi} {n}.",
  "How many {n} are in the report?", "What is the fewest {n} allowed?", "What is the largest quantity of {n} allowed?"),
 ("The permitted amount of {n} is no less than {lo}. It does not exceed {hi}.",
  "Give the actual number of {n}.", "Find the minimum possible number of {n}.", "Find the maximum possible number of {n}."),
 ("At most {hi} {n} are approved. The required count of {n} is {lo} or greater.",
  "How many {n} are actually approved?", "Give the least number of {n} that can meet both conditions.", "Give the greatest number of {n} that can meet both conditions."),
 ("Count {n} without going over {hi}. It is necessary to use {lo} {n} or more.",
  "Report the exact count of {n}.", "How small can the number of {n} be?", "How large can the number of {n} be?"),
 ("The count of {n} cannot fall below {lo}. It cannot rise above {hi}.",
  "Report the actual tally of {n}.", "What is the smallest admissible tally of {n}?", "What is the highest feasible tally of {n}?"),
 ("The ceiling is {hi} {n}, including that endpoint. The floor is {lo} {n}, including that endpoint.",
  "Determine the precise tally of {n}.", "Determine the lower achievable tally of {n}.", "Determine the upper achievable tally of {n}."),
 ("Any allowed batch of {n} contains {lo} or above and fits a cap of {hi}.",
  "Which count of {n} was used?", "Which batch of {n} uses as little material as possible?", "Which batch of {n} uses as much material as can fit?")
)
def make_synthetic(n,seed,style_ids,areas,small,large):
    cases=[];rng=random.Random(seed)
    seen=set()
    while len(seen)<n:
        style=rng.choice(style_ids); noun=rng.choice(areas)
        a,b=sorted(rng.sample(range(small,large+1),2))
        if (style,noun,a,b) in seen:continue
        seen.add((style,noun,a,b))
        f,*qs=STYLES[style]
        # Same nouns and objective; only values change among feasible interval,
        # unique solution, and contradictory interval.
        spec=[]
        for lo,hi in ((a,b),(a,a),(b,a)):
            outcomes=[]
            for j,q in enumerate(qs):
                label=3 if lo>hi else (2 if lo<hi and j==0 else (0 if j==0 else 1))
                # Independent finite oracle verifies every synthetic label.
                allowed=[x for x in range(0,large+2) if x>=lo and x<=hi]
                expected=3 if not allowed else (2 if j==0 and len(allowed)>1 else (0 if j==0 else 1))
                assert label==expected
                outcomes.append((words(f.format(lo=lo,hi=hi,n=noun)),words(q.format(n=noun)),label,j))
            spec.extend(outcomes)
        cases+=spec
    return cases
def pure_num(t):
    try:return float(t) if t[0].isdigit() else 0.
    except ValueError:return 0.
def gettok(t):return '<number>' if t[0].isdigit() else t
def pack(rows,v):
    seq=[];numbs=[];role=[];y=[]
    cut='|'
    for facts,q,a,_ in rows:
        z=facts+(cut,)+q
        seq.append(torch.tensor([v.get(gettok(t),1) for t in z],dtype=torch.long))
        numbs.append(torch.tensor([[pure_num(t)/100.,float(t[0].isdigit())] for t in z],dtype=torch.float))
        role.append(torch.tensor([0]*(len(facts)+1)+[1]*len(q),dtype=torch.bool))
        y.append(a)
    p=nn.utils.rnn.pad_sequence
    return p(seq,batch_first=True),p(numbs,batch_first=True),p(role,batch_first=True),torch.tensor(y)
def chopped(t):
    tk=words(t);places=[i+1 for i,x in enumerate(tk[:-1]) if x in {'.','?','!'} and len(tk)-i>4]
    n=places[-1] if places else max(1,len(tk)-12)
    return tk[:n],tk[n:]
def natural(args):
    src={r['id']:r for r in data(args.source,SHA,True)}
    ctrl=json.loads(Path(args.controls).read_text())
    wit=json.loads(Path(args.witness).read_text());gsm=json.loads(Path(args.gsm).read_text())
    k0=[r['id'] for r in ctrl['reviewed_exact_controls'] if r['type'] not in ('minimum_under_threshold','maximum_under_capacity')]
    k1=[r['id'] for r in ctrl['reviewed_exact_controls'] if r['type'] in ('minimum_under_threshold','maximum_under_capacity')]
    k2=[r['id'] for r in wit['records']]+[r['edited_id'] for r in gsm['witnesses']]+[2582]
    k3=[2742]
    hold=[]
    for cls,L in enumerate((k0,k1,k2,k3)):
        for i in L:
            a,b=chopped(src[i]['question'])
            hold.append((a,b,cls,0))
    assert len(hold)==21
    return hold

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.word=nn.Embedding(n,32,padding_idx=0)
        self.seq=nn.GRU(34,48,batch_first=True,bidirectional=True)
        self.h=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,4))
    def forward(self,x,n,r,arm):
        if arm==1:
            x=x.masked_fill(~r,0);n=n.masked_fill(~r[:,:,None],0.)
        ok=x.ne(0)
        a,_=self.seq(torch.cat((self.word(x),n),dim=-1))
        def avg(t):return (a*t[:,:,None]).sum(1)/t.sum(1).clamp_min(1)[:,None]
        return self.h(torch.cat((avg(ok&~r),avg(ok&r)),dim=-1))
def inferred(n,A,arm):
    n.eval()
    with torch.inference_mode():
        x,h,r,_=A
        return torch.cat([n(a,b,c,arm).argmax(1) for a,b,c in zip(x.split(64),h.split(64),r.split(64))])
def report(p,y,group_size):
    y=y.tolist()
    q=[int(a==b) for a,b in zip(p.tolist(),y)]
    c=collections.Counter();d=collections.Counter()
    for a,b in zip(p.tolist(),y):c[b]+=int(a==b);d[b]+=1
    groups=sum(all(q[i:i+group_size]) for i in range(0,len(q),group_size)) if group_size else None
    exact_not_false=int(sum(p_i!=2 and p_i!=3 for p_i,y_i in zip(p.tolist(),y) if y_i in (0,1)))
    return dict(n=len(y),correct=sum(q),by_class=[(d[k],c[k]) for k in range(4)],
                complete_groups=groups,answerable_not_refused=exact_not_false)
def lexical(rows):
    def pred(f,q):
        joined=' '.join(q)
        if any(k in joined for k in ('least','minimum','maximum','highest','biggest','largest','fewest','greatest','smallest','how small','how large','lower achievable','upper achievable','as little','as much','at least')):
            return 1
        if list(positions(f)) or any(w in f for w in ('cap','ceiling','floor','requires','permits')):
            return 2
        return 0
    return torch.tensor([pred(f,q) for f,q,_,_ in rows])
def fit(v,T,D,H,N,seed,steps,progress):
    torch.manual_seed(seed);nets=[Net(v),Net(v)];nets[1].load_state_dict(nets[0].state_dict())
    opt=[torch.optim.AdamW(n.parameters(),lr=.002,weight_decay=.01) for n in nets]
    rng=random.Random(seed+4591);best=[None,None]
    t=time.monotonic()
    for i in range(1,steps+1):
        ix=rng.choices(range(len(T[0])),k=24)
        x,z,r,y=(j[ix] for j in T)
        for arm,(n,o) in enumerate(zip(nets,opt)):
            n.train();o.zero_grad(set_to_none=True);out=n(x,z,r,arm)
            loss=F.cross_entropy(out,y)
            loss.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);o.step()
            if i%150==0 or i==steps:
                d=report(inferred(n,D,arm),D[-1],9);key=(d['complete_groups'],d['correct'],-i)
                if best[arm] is None or key>best[arm][0]:
                    best[arm]=(key,i,d,{k:w.detach().clone() for k,w in n.state_dict().items()})
        if i%150==0 or i==steps:
            journal(progress,'optimizer_progress',seed=seed,step=i,work_s=time.monotonic()-t)
    res=[]
    for arm,(key,i,d,state) in enumerate(best):
        n=nets[arm];n.load_state_dict(state)
        res.append(dict(arm=('facts_and_goal','goal_only')[arm],step=i,dev=d,
                    held_forms=report(inferred(n,H,arm),H[-1],9),
                    natural=report(inferred(n,N,arm),N[-1],None)))
    return dict(seed=seed,fit_wall_s=time.monotonic()-t,arms=res)
def main():
    p=argparse.ArgumentParser()
    for k in ('source','controls','witness','gsm','out','progress'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);p.add_argument('--steps',type=int,default=900)
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    train=make_synthetic(800,37,(0,1,2,3),DOMAINS[:7],2,60)
    dev=make_synthetic(150,83,(4,),DOMAINS[:7],2,60)
    held=make_synthetic(180,109,(5,6),DOMAINS[7:],61,95)
    panel=natural(a); assert not Path(a.progress).exists()
    v={w:i+2 for i,w in enumerate(sorted({gettok(w) for f,q,_,_ in train for w in f+('|',)+q}))}
    T,D,H,N=(pack(z,v) for z in (train,dev,held,panel))
    rows=[];journal(a.progress,'begin',fit=len(train),development=len(dev),held_forms=len(held),natural=len(panel),steps=a.steps)
    for seed in (37,83):
        r=fit(len(v)+2,T,D,H,N,seed,a.steps,a.progress);rows.append(r);journal(a.progress,'seed_closed',data=r)
        print(r,flush=True)
    atomic_json(a.out,dict(route='balanced_fact_goal_counterfactual_fit',rows=rows,fit=len(train),
        dev=len(dev),held_forms=len(held),natural=len(panel),steps=a.steps,
        lexical_held=report(lexical(held),H[-1],9),lexical_natural=report(lexical(panel),N[-1],None),
        caution='Synthetic numeric substitutions are grouped, not independent natural items. Natural set is reviewed and small; text/labels excluded from all fit, threshold, and stopping choices.'))
if __name__=='__main__':main()

"""V369: train weakly supervised numeric mention ranker; dev never enters fit."""
import v368 as b
from pathlib import Path
import json,re,time,itertools,random,collections,math,os
import torch
from torch import nn
from torch.nn import functional as F
P=re.compile(r'\b[a-z]{2,}\b')
STOP=set('how many more fewer less than did do does the a an was were of in on to is are have has had and or by at for with their its what which this that had there as from'.split())
def words(s):return set(P.findall(s.lower()))-STOP
def build(data,held):
 rows=[];prep=b.C.Counter();seen=set()
 for pid,obj in sorted(data.items()):
  text=obj['passage'];ph=b.hashlib.sha256(b.norm(text).encode()).digest()
  if ph in seen or (held and ph in b.trainp):continue
  seen.add(ph)
  allnums=[(m.start(),int(m.group().replace(',',''))) for m in b.numbers.finditer(text)]
  if not 2<=len(allnums)<=48:continue
  ns=[(p,n,words(text[max(0,p-74):p+74])) for p,n in allnums if n<=999]
  if len(ns)<2:continue
  ij=[(i,j) for i,j in itertools.combinations(range(len(ns)),2) if ns[i][1]!=ns[j][1]]
  for row in obj['qa_pairs']:
   q=row['question'];m=b.pattern.search(q)
   if not m or not re.search(r'[!?]',q):continue
   a=row['answer'].get('number','').strip().replace(',','')
   if not a.isdecimal() or not 1<=int(a)<=999:continue
   y=int(a)
   if held:
    vs=[v.get('number','').strip().replace(',','') for v in row.get('validated_answers',[])]
    if not vs or any(not v.isdecimal() or int(v)!=y for v in vs):continue
   true=[k for k,(i,j) in enumerate(ij) if abs(ns[i][1]-ns[j][1])==y]
   if len(true)!=1:continue
   l,rr=q.lower().split('than',1);L,R,Q=words(l),words(rr),words(q)
   def sc(s,t):return len(s&t)/max(1,len(s))
   feats=[]
   for i,j in ij:
    a,x,A=ns[i];d,z,B=ns[j]
    l_a,l_b,r_a,r_b=sc(L,A),sc(L,B),sc(R,A),sc(R,B)
    qa,qb=sc(Q,A),sc(Q,B)
    feats.append([l_a,l_b,r_a,r_b,qa,qb,max(l_a+r_b,l_b+r_a),min(qa,qb),max(qa,qb),math.log1p(d-a)/8,i/len(ns),j/len(ns),math.log1p(abs(x-z))/7,min(x,z)/999,max(x,z)/999])
   rows.append((ph,torch.tensor(feats),true[0]))
 return rows

class Net(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(15,32),nn.Tanh(),nn.Linear(32,1))
 def forward(self,x):return self.net(x).flatten()

torch.set_num_threads(1)
a=build(b.train,False);d=build(b.dev,True)
assert len(a)>=100 and len(d)>=30, (len(a),len(d))
assert not set(x[0] for x in a)&set(x[0] for x in d)
def score(f):
 acc=collections.defaultdict(list)
 for h,x,y in d:acc[h].append(int(f(x)==y))
 return dict(correct=sum(map(sum,acc.values())),total=sum(map(len,acc.values())),roots=len(acc),complete_roots=sum(all(v) for v in acc.values()),multi_roots=sum(len(v)>=2 for v in acc.values()),complete_multi_roots=sum(len(v)>=2 and all(v) for v in acc.values()))
m={'train_rows':len(a),'candidate_rule':score(lambda x:int((x[:,6]+.1*x[:,7]-.05*x[:,9]).argmax())),'nearest':score(lambda x:int(x[:,9].argmin())),'starts':{}}
for s in (37,83):
 random.seed(s);torch.manual_seed(s);w=Net();o=torch.optim.AdamW(w.parameters(),lr=.008)
 st=time.monotonic()
 for _ in range(720):
  _,x,y=a[random.randrange(len(a))]
  o.zero_grad();F.cross_entropy(w(x)[None,:],torch.tensor([y])).backward();o.step()
 with torch.inference_mode():m['starts'][s]=dict(score(lambda x:int(w(x).argmax())),elapsed_seconds=time.monotonic()-st)
 t=Path(f'v369-{s}.tmp');torch.save(w.state_dict(),t);os.replace(t,f'v369-{s}.pt')
 t=Path('v369-progress.tmp');t.write_text(json.dumps(m,indent=2));os.replace(t,'v369-progress.json')
t=Path('v369-results.tmp');t.write_text(json.dumps(m,indent=2));os.replace(t,'v369-results.json');print(json.dumps(m),flush=True)

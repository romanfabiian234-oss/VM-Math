"""Additional independently verified MATH-Perturb certificate panels."""
import argparse,itertools,json,math
from collections import Counter
from pathlib import Path
from research_perturb_cert_v397 import src,rational
PANEL={"residue":(2170,2197,2422),"digits":(975,996),"maps":(1964,)}
def pow_cycle(x,n,m):
 a=[1%m]; seen={a[-1]:0}
 while len(a)<=n:
  v=a[-1]*x%m
  if v in seen:
   l=seen[v];return a[l+(n-l)%(len(a)-l)]
  seen[v]=len(a);a.append(v)
 return a[n]
def solve(i,h):
 if i in PANEL["residue"]:
  m,terms,combine=({2170:(49,[(8,83),(6,83)],lambda a,b:(a+b)**2 if h else a-b),
                     2197:(13,[(2,3 if h else 4),(4,5),(6,7),(8,9)],(lambda *a:sum(a)) if h else (lambda *a:math.prod(a))),
                     2422:(25,[(2,1999)] if h else [(19,1998)],lambda x:x)})[i]
  return combine(*(pow(x,n,m) for x,n in terms))%m,combine(*(pow_cycle(x,n,m) for x,n in terms))%m
 if i==975:
  from fractions import Fraction
  def eligible(n):
   ns=list(map(int,str(n)))
   return 0 in ns if h else sum(ns)==9
  xs=[n for n in range(22,1200,2) if eligible(n)]
  n2=[n for z in range(12) for d in range(10) for u in range(0,10,2)
      if 20<(n:=100*z+10*d+u)<1200 and (("0" in str(n)) if h else z//10+z%10+d+u==9)]
  return Fraction(sum(n%27==0 for n in xs),len(xs)),Fraction(sum(n%27==0 for n in n2),len(n2))
 if i==996:
  div,tot=(7,9) if h else (101,8)
  a=sum(sum(map(int,str(n)))==tot for n in range((999+div)//div*div,10000,div))
  b=sum((1000*w+100*x+10*y+z)%div==0 for w,x,y,z in itertools.product(range(1,10),range(10),range(10),range(10)) if w+x+y+z==tot)
  return a,b
 if i==1964:
  if h:
   assert all(len({p[p[x]] for x in range(7)})==7 for p in itertools.permutations(range(7)))
   return 0,0
  check=sum(len({p[p[x]] for x in range(6)})==1 for p in itertools.product(range(6),repeat=6))
  def onto(k,j):
   return sum((-1)**q*math.comb(j-1,q)*(j-q)**k for q in range(j))
  formula=6*sum(math.comb(5,j-1)*onto(6-j,j) for j in range(1,7))
  return check%1000,formula%1000
 raise ValueError("unknown scope")
def main():
 p=argparse.ArgumentParser()
 for k in ("simple","hard","stage","out"):p.add_argument("--"+k,required=True)
 p.add_argument("--threads",type=int,choices=[1],default=1);a=p.parse_args()
 s,h=(src(k,getattr(a,k)) for k in ("simple","hard"));c=Counter();errs=[]
 for i in PANEL[a.stage]:
  values=[]
  for hard,labels in ((False,s),(True,h)):
   x,y=solve(i,hard)
   if x!=y:raise ValueError(f"solver mismatch {i}")
   c["exact_certificates"]+=1
   try:
    ok=x==rational(labels[i]["answer"])
   except (ValueError,ZeroDivisionError):
    c["unparsed_labels"]+=1;ok=False
   c["label_agreement"]+=ok
   if not ok:errs.append([i,"hard" if hard else "simple"])
   values.append(x)
  c["changed_answer_pairs"]+=values[0]!=values[1]
 with open(a.out,"x",encoding="utf-8") as f:json.dump({"route":"audit","counts":c,"mismatch_ids":errs},f,indent=2,sort_keys=True)
if __name__=="__main__":main()

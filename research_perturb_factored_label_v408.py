"""Further exact checks for prime product and minimum proper-divisor count."""
import argparse, json, math, re
from pathlib import Path
from research_perturb_cert_v397 import src,rational
PRIMES=(2,3,5,7,11,13,17,19)
def factors(n,cap):
 if n==1:
  yield ()
 for k in range(min(cap,n),1,-1):
  if n%k==0:
   for tail in factors(n//k,k):yield (k-1,)+tail
def solve_coins(tau):
 choices=[math.prod(p**e for p,e in zip(PRIMES,exps)) for exps in factors(tau,tau) if len(exps)<=len(PRIMES)]
 best=min(choices)
 count=[0]*(best+1)
 for d in range(1,best+1):
  for n in range(d,best+1,d): count[n]+=1
 return best,next(k for k in range(1,best+1) if count[k]==tau)
def solve_prime(n):
 trial=math.prod(x for x in range(2,n) if all(x%d for d in range(2,math.isqrt(x)+1)))%16
 live=set(range(2,n))
 for i in range(2,math.isqrt(n-1)+1):
  if i in live:live.difference_update(range(i*i,n,i))
 return trial,math.prod(live)%16
def label_value(s):
 try:return rational(s)
 except ValueError:
  text=re.sub(r"\s+","",str(s))
  if not re.fullmatch(r"\(\d{1,3}\^\d{1,2}\)(?:\*\(\d{1,3}\^\d{1,2}\)){0,7}",text):raise
  return math.prod(int(a)**int(b) for a,b in re.findall(r"\((\d+)\^(\d+)\)",text))
def main():
 p=argparse.ArgumentParser()
 for k in ("simple","hard","stage","out"):p.add_argument("--"+k,required=True)
 p.add_argument("--threads",type=int,choices=[1],default=1);a=p.parse_args()
 s,h=(src(k,getattr(a,k)) for k in ("simple","hard"))
 if a.stage=="prime":
  i=528; result=[solve_prime(40),solve_prime(50)]
 else:
  i=254; result=[solve_coins(11),solve_coins(105)]
 if any(x!=y for x,y in result):raise ValueError("independent certificates disagree")
 expected=[label_value(x[i]["answer"]) for x in (s,h)]
 o={"route":"complete","id":i,"agreed_solvers":2,"label_agreements":sum(x==z for (x,_),z in zip(result,expected)),
    "answers":[x for x,_ in result]}
 with open(a.out,"x",encoding="utf-8") as f:json.dump(o,f,indent=2,sort_keys=True)
if __name__=="__main__":main()

"""Exact dual-solver certificates for author MATH-Perturb; diagnostics, no fit."""
import argparse, collections, hashlib, itertools, json, math, re
from fractions import Fraction as F
from pathlib import Path
HASH={"simple":"2130821d4235dc1f5d962bee7f84a096651bf98fcb17b6dcfd3d0a48875ba5bb","hard":"418ca51e02f3b639a919dda72b5201ce35ac6c6d7d31c3231735beb4ea012dd7"}
PANEL={"congruence":(12,2176,2420,3165),"decimal":(250,729,2660),"dice":(575,1221,1720)}
def src(k,p):
 b=Path(p).read_bytes()
 if hashlib.sha256(b).hexdigest()!=HASH[k]:raise ValueError("incorrect source")
 rows=[json.loads(x) for x in b.splitlines()]
 d={r["problem_id"]:r for r in rows}
 if len(d)!=len(rows):raise ValueError("duplicate ID")
 return d
def rational(x):
 if type(x)==int:return F(x)
 x=str(x).strip().strip("$")
 m=re.fullmatch(r"\\(?:d|t)?frac\{(-?\d+)\}\{(\d+)\}",x)
 return F(int(m[1]),int(m[2])) if m else F(x)
def lin(a,b,m,lo,hi,largest=False):
 found=[n for n in range(lo,hi+1) if (a*n-b)%m==0]
 d=math.gcd(a,m)
 if b%d:return (None, None if not found else found[0])
 q=m//d; r=(b//d*pow(a//d,-1,q))%q
 asn=(hi-(hi-r)%q) if largest else (lo+(r-lo)%q)
 return (asn if lo<=asn<=hi else None,(found[-1] if largest else found[0]) if found else None)
def crt(cs):
 mod=math.lcm(*(m for _,m in cs))
 brute=next((x for x in range(mod) if all(x%m==r%m for r,m in cs)),0)
 x,k=0,1
 for r,m in cs:
  g=math.gcd(k,m)
  if (r-x)%g:return 0,brute
  q=m//g; x=x+k*((r-x)//g*pow(k//g,-1,q)%q);k*=q;x%=k
 return x,brute
def term(n,d):
 d//=math.gcd(n,d)
 for p in (2,5):
  while d%p==0:d//=p
 return d==1
def long_term(n,d):
 rem=n%d; seen=set()
 while rem and rem not in seen:seen.add(rem);rem=rem*10%d
 return rem==0
def first(pred,lo,hi=None):
 return next(n for n in (range(lo,hi+1) if hi is not None else itertools.count(lo)) if pred(n))
def exact_dice(n,sides,predicate,groups):
 score=sum(predicate(row) for row in itertools.product(range(1,sides+1),repeat=n))
 perm=0
 for row in itertools.combinations_with_replacement(range(1,sides+1),n):
  if groups(row):perm+=math.factorial(n)//math.prod(math.factorial(v) for v in collections.Counter(row).values())
 return F(score,sides**n),F(perm,sides**n)
def solve(i,hard):
 if i==12:return lin(617 if hard else 617-943,943 if hard else 0,18 if hard else 21,1,21)
 if i==2176:return (first(lambda n:math.gcd(n,30 if hard else 2*3*5*7*11)==1,2),first(lambda n:math.gcd(n,5*n*n+30 if hard else 11550)==1,2))
 if i==2420:return lin(110,165,245,100,999,True) if hard else lin(66,198,312,1000,9999)
 if i==3165:return crt([(2,3),(4,5),(6,7),(10 if hard else 5,9)])
 if i==250:
  f=(lambda n:n**3-n) if hard else (lambda n:n)
  a=sum(f(n)%3==0 for n in range(1,241))
  return a,sum(long_term(f(n),240) for n in range(1,241))
 if i==729:
  if hard:
   a=33**2*(math.isqrt(2010)//33+1)**2
   return a,first(lambda n:math.isqrt(n)**2==n and long_term(17*n,66),2011,5000)
  a=33*(2010//33+1)
  return a,first(lambda n:long_term(17*n,66) and long_term(13*n,165),2011,5000)
 if i==2660:
  if hard:
   seq=range(1,202); f=lambda n:201+n
  else:
   seq=range(2,2011); f=lambda n:2010
  return sum(not term(n,f(n)) for n in seq),sum(not long_term(n,f(n)) for n in seq)
 if i==575:
  if hard:return exact_dice(6,6,lambda a:sorted(collections.Counter(a).values())==[1,1,1,1,2],lambda a:sum(a[k]==a[k-1] for k in range(1,6))==1)
  a,b=exact_dice(5,6,lambda a:len(set(a))<5,lambda a:sum(a[k]==a[k-1] for k in range(1,5))>0)
  assert a==1-F(math.perm(6,5),6**5)
  return a,b
 if i==1221:
  if hard:return exact_dice(4,12,lambda a:sum(x>=10 for x in a)>2,lambda a:a[1]>=10)
  a,b=exact_dice(4,20,lambda a:sum(x>=10 for x in a)==2,lambda a:a[1]<10<=a[2])
  assert b==math.comb(4,2)*F(11,20)**2*F(9,20)**2
  return a,b
 if i==1720:
  if hard:
   return exact_dice(5,6,lambda a:sum(x+y==7 for x,y in itertools.combinations(a,2))==1,
     lambda a:sum(a.count(x)*a.count(7-x) for x in (1,2,3))==1)
  a=math.comb(7,2)*F(1,3)**2*F(2,3)**5
  b=F(sum(sum(x in (2,4) for x in a)==2 for a in itertools.product(range(1,7),repeat=7)),6**7)
  return a,b
 raise ValueError("unreviewed scope")
def main():
 p=argparse.ArgumentParser()
 for k in ("simple","hard","stage","out"):p.add_argument("--"+k,required=True)
 p.add_argument("--threads",type=int,choices=[1],default=1);p.add_argument("--receipts",nargs="*",default=[])
 a=p.parse_args();s,h=(src(k,getattr(a,k)) for k in ("simple","hard"))
 if a.stage=="admit":
  if set(s)!=set(h) or any((s[k]["type"],s[k]["original_split"])!=(h[k]["type"],h[k]["original_split"]) for k in s):
   raise ValueError("inconsistent author pairing")
  x={"route":"ready","source_roots":len(s),"preregistered_counts":{k:len(v) for k,v in PANEL.items()}}
 elif a.stage=="analysis":
  prev=[json.loads(Path(p).read_text()) for p in a.receipts]
  x={"route":"no_fit","panels":prev,"reason":"Diagnostic selected certificate scope; MATH parent overlap cannot be ruled out."}
 else:
  c=collections.Counter();miss=[];changed=0
  for i in PANEL[a.stage]:
   answers=[]
   for is_h,labels in ((False,s),(True,h)):
    left,right=solve(i,is_h)
    if left!=right:raise ValueError(f"independent solvers disagree {i}")
    answers.append(left);c["dual_agreement"]+=1
    try: published=rational(labels[i]["answer"])
    except (ValueError,ZeroDivisionError):
     c["label_format_not_matched"]+=1;continue
    c["label_agreement"]+=left==published
    if left!=published:miss.append({"id":i,"side":"hard" if is_h else "simple"})
   changed+=answers[0]!=answers[1]
  x={"route":"audited","counts":c,"changed_answer_pairs":changed,"nonmatching_label_ids":miss}
 with open(a.out,"x",encoding="utf-8") as f:json.dump(x,f,indent=2,sort_keys=True)
if __name__=="__main__":main()

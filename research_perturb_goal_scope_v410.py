"""Validate goal semantics by exact certificates on two fresh MATH-Perturb roots."""
import argparse,itertools,json,math,re
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from research_perturb_cert_v397 import src,rational

def max_chain_sum(weights,bound):
 # Exact dynamic program: best sum for each last vertex value.
 dp=[-10**30]+[weights[0]*x for x in range(1,bound)]
 for w in weights[1:]:
  pref=list(itertools.accumulate(dp,max))
  dp=[-10**30]+[w*x+pref[bound-x] for x in range(1,bound)]
 return max(dp)
def minimax(hard):
 w,t,m,vec=((1,2,3,2,1),2010,403,(398,1,402,1,402)) if hard else ((1,2,1,1,1),2017,673,(671,2,671,1,670))
 bound=lambda M:5*M-1 if hard else 3*M
 assert bound(m-1)<t<=bound(m)
 assert min(vec)>0 and sum(a*b for a,b in zip(w,vec))==t
 assert max(a+b for a,b in zip(vec,vec[1:]))==m
 assert max_chain_sum(w,m-1)<t<=max_chain_sum(w,m)
 return m

def cats(hard,wrong_goal=False):
 sizes=(4,5,3) if hard else (4,6,2)
 target=2 if hard and not wrong_goal else 3
 physical=[i for i,n in enumerate(sizes) for _ in range(n)]
 every=math.comb(12,5)
 a=sum(len(set(physical[i] for i in p))==target for p in itertools.combinations(range(12),5))
 b=sum(math.prod(math.comb(n,x) for n,x in zip(sizes,k)) for k in itertools.product(*(range(n+1) for n in sizes)) if sum(k)==5 and sum(x>0 for x in k)==target)
 assert a==b
 return F(a,every)

def candidate(text):
 q=text.rsplit("?",1)[0].rsplit(".",1)[-1].casefold()
 if "exactly two categories" in q:return "exact_two_categories"
 if "at least one" in q and "each of" in q:return "all_categories"
 if "smallest possible value of" in q and "largest of" in text.casefold():return "min_of_max"
 return "unbound"
def control(text):
 if "probability" in text.casefold():return "all_categories"
 return "max" if "largest" in text.casefold() else "min"

def main():
 p=argparse.ArgumentParser()
 for k in ("simple","hard","stage","out"):p.add_argument("--"+k,required=True)
 p.add_argument("--threads",type=int,choices=[1],default=1);p.add_argument("--receipts",nargs="*",default=[]);a=p.parse_args()
 if a.stage=="decision":
  receipts=[json.loads(Path(k).read_text()) for k in a.receipts]
  x={"route":"no_fit","answers_verified":sum(r["labels_matched"] for r in receipts),"notes":"Two source roots; no language transfer estimate."}
 else:
  s,h=(src(k,getattr(a,k)) for k in ("simple","hard"))
  if a.stage=="nested":
   idx=1005; truth=["min_of_max"]*2; values=[minimax(False),minimax(True)]
  else:
   idx=3155;truth=["all_categories","exact_two_categories"];values=[cats(False),cats(True)]
   assert cats(True,wrong_goal=True)!=cats(True)
  labels=[s[idx],h[idx]]
  x={"route":"verify","labels_matched":sum(v==rational(r["answer"]) for v,r in zip(values,labels)),
     "structure_plan_matches":sum(candidate(r["problem"])==q for r,q in zip(labels,truth)),
     "first_cue_matches":sum(control(r["problem"])==q for r,q in zip(labels,truth)),
     "answers":[str(x) for x in values]}
  if a.stage=="cats":x["wrong_plan_same_hard_facts"]=str(cats(True,wrong_goal=True))
 with open(a.out,"x",encoding="utf-8") as f:json.dump(x,f,indent=2,sort_keys=True)
if __name__=="__main__":main()

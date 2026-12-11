"""Independently verify a selected source disagreement or clean an audited row."""
import argparse, hashlib,json
from pathlib import Path
from research_perturb_cert_v397 import src,rational

def main():
 p=argparse.ArgumentParser()
 for k in ("hard","prior","mode","out"):p.add_argument("--"+k,required=True)
 p.add_argument("--threads",type=int,choices=[1],default=1);a=p.parse_args()
 row=src("hard",a.hard)[996]; label=int(rational(row["answer"]))
 receipt=json.loads(Path(a.prior).read_text())
 if a.mode=="conflict":
  if receipt["mismatch_ids"]!=[[996,"hard"]]:raise ValueError("unsupported conflict")
  # Digit sum nine implies divisibility by nine, so the candidates must be multiples of 63.
  matched=[n for n in range(63*((1000+62)//63),10000,63) if sum(map(int,str(n)))==9]
  if any(n%7 or len(str(n))!=4 for n in matched):raise ValueError("invalid witness")
  x={"route":"label_disagreement" if len(matched)!=label else "agrees","enumeration":len(matched),
     "published":label,"source_id":996,"witness_sha256":hashlib.sha256(json.dumps(matched).encode()).hexdigest()}
 elif a.mode=="clean":
  x={"route":"review_ready","count":receipt["counts"]["label_agreement"]}
 else:raise ValueError("bad stage")
 with open(a.out,"x",encoding="utf-8") as f:json.dump(x,f,indent=2,sort_keys=True)
if __name__=="__main__":main()

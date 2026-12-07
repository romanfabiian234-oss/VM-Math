"""Audit the scope boundary separately from the synthetic positive population."""
from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from checkout_ir import ROLES, Sample, allowed, assess, decode, parse, panels, probabilities


# All labels and contract decisions fixed as a separate challenge, not used for fitting.
CASES=(
 ("There are 4 mugs in the basket. The sticker on one mug reads $12. They take 10% off the merchandise. The local tax rate is 5%. The courier charges $3 to bring the parcel. Find the final bill?", "1209/25"),
 ("The retailer charges $6.25 for a single unit. The shopper buys 2 items. Postage is a flat $2.40. A discount of 40% is applied. Find the final bill?", "99/10"),
 ("The courier charges $4 to bring the parcel. There are 3 mugs in the basket. The sticker on one mug reads $11. The receipt is numbered 90214. Find the subtotal?", "33"),
 ("There are 5 mugs in the basket. The sticker on one mug reads $8. The coupon cuts the item charge by 25%. Find the discount saving?", "10"),
 ("The buyer selected 3 notebooks. A single notebook carries a tag of $4.25. The local tax rate is 8%. Find the final bill?", "1377/100"),
 ("The shopper buys 2 items. Each unit costs $9.99. Shipping is $6. Find the final bill?", "1299/50"),
 ("The order contains 5 units. Each unit costs $20. A later optional gift card costs $9. Find the final bill?", None),
 ("There are 3 mugs in the basket. The sticker on one mug reads $14. The merchant refunds $3. Find the final bill?", None),
 ("There are 4 mugs in the basket. The sticker on one mug reads $8. Payment is required in 12 weeks. Find the final bill?",None),
 ("The shopper buys 3 items. Each unit costs $13. The bags weigh 5 ounces. Find the final bill?",None),
 ("There are 4 mugs in the basket. The sticker on one mug reads $8. A surcharge for a membership is 10%. Find the final bill?",None),
 ("The buyer selected 3 notebooks. A single notebook carries a tag of $8. Shipping is not $4. Find the final bill?",None),
 ("The buyer selected 3 notebooks. A single notebook carries a tag of $8. If you use a coupon it takes off 10%. Find the final bill?",None),
 ("The shopper buys 3 items. Each unit costs $12. The future sales tax is 15%. Find the final bill?",None),
 ("There are 2 mugs in the basket. The sticker on one mug reads $9. Import tax is 6%. The discount is not 10%. Find the final bill?",None),
 ("The shopper buys 3 items. Each unit costs $4. A Canadian delivery fee is $4 CAD. Find the final bill?",None),
 ("The shopper buys 3 items. Each unit costs $4. Shipping is $2. Postage is $5. Find the final bill?",None),
 ("The shopper buys 3 items. Each unit costs $4. Find the profit?",None),
)


ANCHORS={
 "quantity":r"\b(?:order contains|shopper buys|bought|purchased|customer takes|parcel has|they order|in the basket|buyer selected)\b",
 "price":r"\b(?:each|per-item|unit is priced|single|one|every|per unit)\b",
 "discount":r"\b(?:discount|coupon|markdown|takes? off|savings|reduction|reduces|cuts)\b",
 "tax":r"\b(?:tax|sales levy)\b",
 "shipping":r"\b(?:delivery|shipping|freight|postage|courier|carrier|mailing)\b",
 "irrelevant":r"\b(?:id|identifier|code|numbered|order number|invoice number)\b",
}
EXCLUDED=r"\b(?:optional|refund\w*|not|if|unless|future|possible|maybe|estimated)\b"


def verify(facts,roles):
    # An explicit domain firewall. It is not a verifier of arbitrary English.
    if roles is None or len(facts)!=len(roles):
        return False
    for f,r in zip(facts,roles):
        clause=f.clause.lower()
        if re.search(EXCLUDED,clause) or not re.search(ANCHORS[r],clause) or not allowed(r,f):
            return False
    return True


def scored(d,weights,ordered,p,m,mode,guard):
    parse_rows=[parse(x.text) for x in d]
    probs=probabilities(parse_rows,weights,ordered) if weights else [None]*len(d)
    out={"supported":sum(x.gold is not None for x in d),"n":len(d),
         "answers":0,"exact":0,"wrong_supported":0,"false_accept":0}
    for x,(fs,t),q in zip(d,parse_rows,probs,strict=True):
        a,r=decode(fs,t,q,mode,p,m)
        if guard and not verify(fs,r): a=None
        if a is not None:
            out["answers"]+=1
            out["exact"]+=a==x.gold
            out["wrong_supported"]+=x.gold is not None and a!=x.gold
            out["false_accept"]+=x.gold is None
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    hard=[Sample(x,Fraction(y) if y is not None else None,None,"manual-boundary") for x,y in CASES]
    tests=panels(2)
    out={"challenge_sha256":sha256(repr(CASES).encode()).hexdigest(),"rules":{},"models":[]}
    for guard in (False,True):
        out["rules"][str(guard)]={"hard":scored(hard,None,False,0,0,"rules",guard),
                                 "test":scored(tests,None,False,0,0,"rules",guard)}
    for w in sorted(Path("checkpoints").glob("checkout-*.npz")):
        with np.load(w,allow_pickle=False) as z:
            meta=json.loads(str(z["meta"]));weights=(z["w"],z["u"])
            if tuple(meta["roles"])!=ROLES:raise ValueError("checkpoint labels changed")
        run={"weight":w.name,"rows":{}}
        for guard in (False,True):
            assert meta["schema"]==1
            args=(weights,meta["ordered"],meta["minp"],meta["margin"],"constrained",guard)
            run["rows"][str(guard)]={"hard":scored(hard,*args),"test":scored(tests,*args)}
        out["models"].append(run)
    a.out.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out["rules"],indent=2))


if __name__=="__main__":main()

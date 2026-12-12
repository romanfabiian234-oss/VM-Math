"""Matched intervention on formal developer expressions only.

Change which clause appears first without changing a single word inside
either clause. Predictions from already frozen models. No model selection.
"""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
import json,argparse
import d12xar_blind as B
C=B.C;R=C.R;E=C.E
def clauses():
    rows=R.synthetic();out=[]
    for j in range(0,len(rows),6):
        t,p,i,_=rows[j]
        def divide(text):
            k=text.index('.')+1
            return text[:k],text[k:]
        a,b=divide(rows[j][0]);c,d=divide(rows[j+1][0])
        for k,(statement,goal)in enumerate([(a,b),(c,d),(a,d),(c,b)]):
            left,right=statement+goal,goal+statement
            assert Counter(left)==Counter(right) and left!=right
            assert statement.count('subtotal')==goal.count('subtotal')==1
            out.append((left,right,p,i,k))
    assert len(out)==576 and len({t for pair in out for t in pair[:2]})==1152
    return out

def compare(rows,predictor):
    texts=[' '.join(t)for row in rows for t in row[:2]]
    all_predictions=predictor(texts)
    parts=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for entry in all_predictions:
        seed,arm,k=[entry[a]for a in ('seed','arm','k')]
        results=parts[seed][arm]
        assert len(entry['plans'])==2*len(rows)
        for i,(_,_,p,idx,j)in enumerate(rows):
            if C.block(p)!=k:continue
            a,b=[E.key(tuple(plan))for plan in entry['plans'][2*i:2*i+2]]
            y=E.key(p);left=a==y;right=b==y
            for tag in ('total','matched' if j<2 else 'crossed'):
                results[tag].update(n=1,statement_first=int(left),goal_first=int(right),both=int(left and right),
                    changed=int(a!=b),lost=int(left and not right),gained=int(right and not left))
    for seed,f in parts.items():
        for arm,groups in f.items():assert groups['total']['n']==576
    return dict(route='frozen_formal_clause_order',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        adapter=sha256(Path(B.__file__).read_bytes()).hexdigest(),receipts=B.PIN,
        data_pin=R.digest(rows),predictions=R.digest(all_predictions),scores=parts,
        note='Development only, not the independent author panel. Four paired forms per program; assignment routing is offline only after input-only forecasts for every state. Same words and punctuation; ordering changes local boundaries, relative positions and clause markers concurrently.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args()
    rows=clauses();d=compare(rows,B.frozen(a.out.parent))
    with a.out.open('x')as f:json.dump(d,f,indent=2,sort_keys=True)
if __name__=='__main__':main()

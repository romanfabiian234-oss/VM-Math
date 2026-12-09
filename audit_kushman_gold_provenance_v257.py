"""Explain two public releases' gold-vector differences; no training or data release."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from collections import Counter
from audit_kushman_literal_system_v253 import MIT,SHA,PREFIX,canon
from experiment_queue import atomic
def audit(source,mit):
 raw=mit.read_bytes();assert sha256(raw).hexdigest()==MIT and sha256(source.read_bytes()).hexdigest()==SHA
 x={r['iIndex']:r for r in json.loads(raw,parse_float=Decimal)}
 with ZipFile(source) as z:y=json.loads(z.read(PREFIX+'kushman.json'),parse_float=Decimal)
 c=Counter()
 for r in y:
    old=x.get(r['iIndex']);c['rows']+=1
    if old is None or canon(old['sQuestion'])!=canon(r['sQuestion']):
        c['not_text_matched']+=1;continue
    a=sorted(map(Fraction,old['lSolutions']));b=sorted(map(Fraction,r['lSolutions']))
    if a==b:c['exact_vector']+=1
    elif len(a)!=len(b):
        c['different_cardinality']+=1
        if set(a)<set(b):c['cardinality_mit_subset']+=1
        elif set(b)<set(a):c['cardinality_reannotation_subset']+=1
        else:c['cardinality_not_exact_subset']+=1
    elif all(abs(z-w)<=Fraction(1,10000) for z,w in zip(a,b)):
        c['same_cardinality_near_only']+=1
    else:c['same_cardinality_value_disagreement']+=1
 return dict(counts=dict(c),original_sha=MIT,aligned_archive_sha=SHA)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('source','mit','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',required=True,type=int,choices=[1]);a=p.parse_args();atomic(a.out,audit(a.source,a.mit))

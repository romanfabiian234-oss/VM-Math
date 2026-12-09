"""Count lower-bound overlaps; do not treat unmatched MultiMWP text as independent."""
import argparse,json,re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from audit_kushman_literal_system_v253 import MIT,SHA,PREFIX,canon
from experiment_queue import atomic
SRC='27e05ad12b5f31530352000a333f2155a862b8fe68f7fd19d0fb540ef8485f00'
LICENSE='231fce4eafb09431de694abe87f713701654066590d6fb2da80364ba89840313'
def mask(s):
    return re.sub(r'\d+(?:\.\d+)?','#',s)
def verify(a):
    blob=a.candidate.read_bytes()
    assert sha256(blob).hexdigest()==SRC and sha256(a.license.read_bytes()).hexdigest()==LICENSE
    assert sha256(a.source.read_bytes()).hexdigest()==SHA and sha256(a.mit.read_bytes()).hexdigest()==MIT
    with ZipFile(a.source) as z:
        refs={f:json.loads(z.read(PREFIX+f+'.json')) for f in ('draw','dolphin_t2_final')}
    refs['mit_alg514']=json.loads(a.mit.read_bytes())
    qs=[canon(x) for x in blob.decode().splitlines() if x.strip()]
    uniq=set(qs)
    assert all(uniq) and mask(canon('A 3.5-foot pipe has 12 inches.'))=='a # foot pipe has # inches'
    hits=defaultdict(dict);all_exact=set();all_mask=set()
    for k,rows in refs.items():
        clean={canon(row['sQuestion']) for row in rows}
        masked={mask(x) for x in clean}
        exact=uniq&clean;near={q for q in uniq if mask(q) in masked}
        hits[k]={'exact':len(exact),'masked_inclusive':len(near)}
        all_exact.update(exact);all_mask.update(near)
    return dict(rows=len(qs),unique=len(uniq),union_exact=len(all_exact),union_masked_inclusive=len(all_mask),
                hits=dict(hits),admitted=False,candidate_sha=SRC,license_sha=LICENSE,
                source_commit='b59adfa25b5af6ba6e67b70835c120fe5d192cd8',
                rejection='Known derivative source; English algebra release text only, no paired gold or held provenance in examined file.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('candidate','license','source','mit','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,verify(a))

"""Count feature collisions on the sealed blind V109 panel without exporting questions."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from neural_alias_boundary_v109 import source, score, validate
from neural_alias_span_v107 import feature_rows

p=ArgumentParser(description=__doc__)
p.add_argument('--panel',required=True,type=Path)
p.add_argument('--seal',required=True)
a=p.parse_args()
raw=a.panel.read_bytes()
if sha256(raw).hexdigest()!=a.seal:
    raise ValueError('fixture hash mismatch')
rows=json.loads(raw)['items']
validate(rows)
out={'rows':len(rows),'feature_structure':dict(Counter(r['pair_family'] for r in rows)),'metrics':{}}
torch.set_num_threads(1)
for s in (37,83):
    h=source(Path(f'checkpoints/v108-function-word-filter/filter-{s}/weights.npz'))
    c=Counter()
    for r in rows:
        f=torch.tensor(feature_rows(r['prompt'],True,True))
        t=torch.tensor(r['eligible'])
        z=score(h,r['prompt'])
        lo,hi=z[t].min(),z[~t].max()
        c.update(all_feature_rows_identical=bool((f==f[0]).all()),
                 no_positive_lexical_path=bool((f[t]==0).all()),
                 gold_boundary_tie=bool(lo==hi),gold_rank_inversion=bool(lo<hi),
                 strict_separation=bool(lo>hi))
    out['metrics'][str(s)]=dict(c)
print(json.dumps(out,indent=2))

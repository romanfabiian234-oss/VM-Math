"""Isolate two observed English syntax gaps; retain the original controls."""
import argparse
from functools import partial
from pathlib import Path
from proofwriter_owa import parse_query,parse_theory
from proofwriter_owa_probe import DIAG,audit

DIAGNOSTIC=DIAG|{
    'RelNeg-OWA-D3-713','RelNoneg-OWA-D3-810','RelNeg-OWA-D3-82',
    'RelNeg-OWA-D3-279','RelNeg-OWA-D3-994','RelNeg-OWA-D3-1384',
    'RelNeg-OWA-D3-156','RelNeg-OWA-D3-1407','RelNoneg-OWA-D3-794',
    'RelNoneg-OWA-D3-898','RelNoneg-OWA-D3-1555','RelNoneg-OWA-D3-1592',
}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    audit(a.data,a.out,parser=partial(parse_theory,wide=True),diagnostic=DIAGNOSTIC,
          query_parser=partial(parse_query,wide=True))

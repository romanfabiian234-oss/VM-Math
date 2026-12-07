"""Compare the old and new parser arms over exactly the same frozen panels."""
import argparse
import json
from pathlib import Path
from bbh_swaps import run

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps({"old":run(a.data,a.checkpoint,False),"with_two_verbs":run(a.data,a.checkpoint,True)},sort_keys=True,indent=2)+"\n")

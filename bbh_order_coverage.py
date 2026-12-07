"""Paired frozen-panel coverage after isolated grammar normalization."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import time

from bbh_order import NAMES,predict


def grade(row,n,mode):
    try:
        answer,_=predict(row["input"],n,mode)
        return ("right" if answer==row["target"] else "wrong"),""
    except ValueError as e:
        return "refused",str(e)


def run(folder):
    now=time.process_time()
    results={}
    for name,n in zip(NAMES,(3,5,7),strict=True):
        raw=(folder/f"logical_deduction_{name}_objects.json").read_bytes()
        if len(raw)>220000:raise ValueError("file_bound")
        rr=json.loads(raw)["examples"]
        cs=Counter(total=len(rr))
        cmp=Counter()
        subgroup=Counter()
        for row in rr:
            q=row["input"]
            stem=q.split("Options:")[0]
            seen=n==3 and int.from_bytes(hashlib.sha256(stem.encode()).digest()[:4],"big")%4==0
            a,_=grade(row,n,False)
            b,why=grade(row,n,True)
            cs[b]+=1
            if why:cs["reason_"+why]+=1
            cmp[a+"->"+b]+=1
            if not seen:subgroup[b]+=1
            else:subgroup["dev_rows"]+=1
        results[name]={"sha256":hashlib.sha256(raw).hexdigest(),"counts":cs,"paired":cmp,
                       "without_diagnostic_stems":subgroup}
    return {"panels":results,"cpu_s":time.process_time()-now,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.folder),sort_keys=True,indent=2)+"\n")

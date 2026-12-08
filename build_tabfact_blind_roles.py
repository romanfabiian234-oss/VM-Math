"""Preserve full source tables and blind the order of original paired statements."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_tabfact_official_pairs import FNAME,REV,normalize


PACKET="300e303d456fc23416953ec78af7685efd7788bf168c01a041b9be805159758a"


def commit(path,obj):
    raw=(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes()!=raw:raise FileExistsError("blind packet would change")
    if not path.exists():
        tmp=path.with_suffix(".tmp");tmp.write_bytes(raw);tmp.replace(path)
    return sha256(raw).hexdigest()


def run(a):
    t,cpu=perf_counter(),process_time()
    raw=a.candidates.read_bytes()
    if sha256(raw).hexdigest()!=PACKET:raise ValueError("candidate packet mismatch")
    src=json.loads(raw)
    if len(src)!=20:raise ValueError("fixed panel size differs")
    out=[];keys=[];omit=Counter()
    for row in src:
        file=row["table"]
        if not FNAME.fullmatch(file):raise ValueError("table path leaves the source scope")
        f=a.tables/file
        data=f.read_bytes()
        if len(data)>900000:raise ValueError("oversized original table")
        cells=list(csv.reader(data.decode("utf-8-sig").splitlines(),delimiter="#"))
        if not cells or not cells[0] or any(len(x)!=len(cells[0]) for x in cells):
            omit["irregular_source_table"]+=1;continue
        if len(cells)<3 or len(cells)>40 or len(cells[0])>12:
            omit["too_large_for_blind_packet"]+=1;continue
        size=sum(len(normalize(y)) for x in cells for y in x)
        if size>850 or any(len(y)>1200 for x in cells for y in x):
            omit["too_long_for_complete_evidence"]+=1;continue
        tag=row["id"]
        swap=sha256(f"tabfact-blind-roles-dec8:{tag}".encode()).digest()[0]%2
        yes,no=row["positive"],row["negative"]
        claims=[no,yes] if swap else [yes,no]
        out.append(dict(id=tag,header=cells[0],rows=cells[1:],statements=claims))
        keys.append(dict(id=tag,entailed="B" if swap else "A",source_table=file,
                         table_sha256=sha256(data).hexdigest(),page=row["page"],table_tokens=size))
    return dict(revision=REV,eligible=len(out),preselected=len(src),excluded=omit,
                complete_original_tables=True,blind_sha256=commit(a.blind,out),
                key_sha256=commit(a.key,keys),wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("candidates","tables","blind","key"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))

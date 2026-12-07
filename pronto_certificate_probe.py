"""Counterexample witnesses and individual checked contradiction certificates."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
import zipfile

from pronto_certificate import build,check
from pronto_horn_probe import SHA,SOURCE,REF
from pronto_oxford import parse_ground
from pronto_sat import Cap,problem,Unsupported

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if sha256(a.archive.read_bytes()).hexdigest()!=SHA:
        raise ValueError('wrong archive')
    t,cpu=perf_counter(),process_time()
    all_rows=Counter()
    with zipfile.ZipFile(a.archive) as z:
        for file in z.infolist():
            if not file.filename.endswith('.json') or '/' in file.filename:
                continue
            if file.file_size>2_000_000:
                raise ValueError('panel too large')
            for data in json.loads(z.read(file.filename)).values():
                v=data['test_example']
                all_rows['rows']+=1
                try:
                    cnf,yes,no,size=problem(v['question'],v['query'],ground_parser=parse_ground)
                    db=build(cnf,size)
                    all_rows['base_checked']+=check(cnf,size,db)
                    if not db.satisfied:
                        all_rows['inconsistent_premises']+=1
                        continue
                    trace=build(cnf+no,size)
                    all_rows['refutation_checked']+=check(cnf+no,size,trace)
                    all_rows['derived']+=not trace.satisfied
                    all_rows['countermodels']+=trace.satisfied
                    all_rows['max_nodes']=max(all_rows['max_nodes'],db.nodes,trace.nodes)
                except (Cap,Unsupported,RecursionError):
                    all_rows['unresolved']+=1
    a.out.write_text(json.dumps(dict(source=SOURCE,revision=REF,archive_sha256=SHA,counts=dict(all_rows),
                     cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                     peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+'\n')
    assert all_rows['rows']==all_rows['base_checked']+all_rows['unresolved']
    assert all_rows['refutation_checked']==all_rows['derived']+all_rows['countermodels']


if __name__=='__main__':
    main()

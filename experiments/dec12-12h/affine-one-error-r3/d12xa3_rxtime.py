"""RX1 paired timing, locked workloads. No fit or claim beyond a single CPU environment."""
from pathlib import Path
from collections import defaultdict,Counter
import time,platform,statistics,argparse,json
import d12xa3_rxproof as V
H=V.H;X=V.X
assert H(Path(V.__file__))=='a9a968794527c86648aa8828eb1cac8654d8ae787b05341c919417be014f006b'
assert H(Path(X.__file__))=='50dc733e0c68f8092e3daed5b5e0e38a43c48f59dee0032b2dd0a803af4a9ae7'
PROOF='0f5a8158a68f7ffea1f2cb879d410cd85549169de6eecaf7ad508d50d5ba17d9'

def batch(rows,method):
    return [X.solve(n,E,method) for n,E in rows]
def measure(inp,proof):
    assert H(proof)==PROOF
    pack=defaultdict(list)
    for n,sty,ch,seed,E in V.read(inp,V.TIMED):
        pack[n,sty].append((n,E))
    assert len(pack)==12
    cells=[];methods=['rebuild','rollback']
    for k,((n,sty),rows)in enumerate(pack.items()):
        assert len(rows)==12
        times=defaultdict(list)
        ref=batch(rows,'rebuild')
        assert ref==batch(rows,'rollback')
        for j in range(5):
            for method in (methods if ((j+k)%2==0) else methods[::-1]):
                start=time.perf_counter_ns()
                got=batch(rows,method)
                times[method].append(time.perf_counter_ns()-start)
                assert got==ref
        med={m:statistics.median(tt)for m,tt in times.items()}
        cells.append(dict(n=n,style=sty,rows=len(rows),trials_ns=times,median_ns=med,
             ratio=med['rebuild']/med['rollback'],statuses=Counter(row['status']for row in ref),
             observations=sum(row['observed']for row in ref),candidates=sum(row['candidate_count']for row in ref)))
    summary={}
    for n in sorted(set(r['n']for r in cells)):
        t={m:sum(r['median_ns'][m]for r in cells if r['n']==n)for m in methods}
        t['ratio']=t['rebuild']/t['rollback'];summary[n]=t
    return dict(cells=cells,summary=summary,headroom=all(summary[n]['ratio']>=2 for n in [128,512]))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path);p.add_argument('--threads')
    p.add_argument('--timing',type=Path);p.add_argument('--proof',type=Path);a=p.parse_args()
    res=measure(a.timing or a.out.with_name('d12xa3-rxdata.timing.jsonl'),a.proof or a.out.with_name('d12xa3-rxproof.json'))
    a.out.write_text(json.dumps(dict(route='RX1 single CPU exact-count comparison',source_sha=H(Path(__file__)),timing=V.TIMED,proof=PROOF,python=platform.python_version(),architecture=platform.machine(),**res),sort_keys=True,indent=1))

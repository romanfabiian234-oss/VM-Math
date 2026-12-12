"""Verify raw, derived and new-cohort identities before any transfer test."""
from pathlib import Path
import sys,hashlib,json,argparse
from collections import Counter
import d12xar_study_data as R
PINS={"d12a_critic_portable.py":"b875ac7936a58342dbfcc238b9920b23bae69146","d12a_role_geometry.py":"ef0595acf09cd6fad511b1b1b389d8e247f9c331","d12a_projection_runtime.py":"efdf66dbdb7e26863f9ac9c9d554e475cfabf003","d12a_plain_integer.py":"a4a5eab36a0fea29442410c77a21a7c6024104b1","d12xa_pairwise_public.py":"28b485a8fb1ef6391a26b2ecd8483cfca384fe8f","d12xa_units_public.py":"ae14f049fe480245254c0da16f7be0619e427da0","d12xa_propagation_public.py":"00093c02541b8daa5c6f35d2553071dd3198eff3","d12xa_chart_public.py":"2bbefd4ecea432024c7c1be84fd3ca2a011c786a","d12xa_whole_maps.py":"f9feda992b3e34456fbb2ff0bed191906006dff0"}
def modules():
    folder=Path(__file__).resolve().parent/'d12xar_chart'
    for name,digest in PINS.items():
        b=(folder/name).read_bytes()
        if hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()!=digest:raise RuntimeError(name)
    B=R.reader()
    sys.path.insert(0,str(folder))
    import d12xa_whole_maps as W
    assert W.B is B
    return W
def run(src):
    W=modules();U=W.U;B=W.B
    from d12xa_pairwise_public import PIN
    W.torch.set_num_threads(1);W.torch.set_num_interop_threads(1)
    raw=hashlib.sha256(src.read_bytes()).hexdigest()
    T,A,L=U.read(src)
    f,g,meta=U.groups(T,A)
    X,h=R.natural(src);ff,num=R.grouping(X)
    a={r[0]:r[1:4]for r in T if r[4]is None and len(r[2])==3}
    b={r[0]:r[1:4]for r in X}
    assert a==b
    assert len(X)==len(a)==390 and B.fingerprint([T,A])==PIN
    assert R.digest([R.synthetic(),X,ff])=='5f0332fab0e26a7f3c0a8e916eaede5a343e5bf459faa10183c5165c3db4c640'
    # No auxiliary examples will be combined with the new folds until
    # they can be grouped with exactly the matching source policy.
    index={r[0]:j for r,j in zip(T,f)}
    paired=[[0]*3 for _ in range(3)]
    for r,k in zip(X,ff):paired[index[r[0]]][k]+=1
    main=[r for r in T if r[4]is None]
    _,hist=W.prepare(main,L)
    return dict(route='derived_and_raw_pins',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        root_commit='bc8896a24de0e01d485902663ce12fb0e35c5061',blobs=PINS,raw_sha=raw,source_raw_target=B.SHA['train'],
        primary=len(T),physical=len(main),auxiliary=len(A),labeled=len(L),formal_map_counts=hist,
        derived_fingerprint=B.fingerprint([T,A]),derived_target=PIN,
        all_390_text_plan_values_identical=True,old_new_fold_crosstab=paired,groups_primary=num,
        note='Raw SHA is different from the structured primary and auxiliary fingerprint by definition. Same published upstream read, different folds; never an independent natural test.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train',type=Path,required=True)
    a=p.parse_args()
    out=run(a.train)
    with a.out.open('x')as f:json.dump(out,f,sort_keys=True,indent=2)
if __name__=='__main__':main()

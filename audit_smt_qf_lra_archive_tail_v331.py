"""Sample unseen tail families of the 2025 affine SMT archive under firm budgets."""
import argparse,collections,hashlib,json,subprocess,tarfile
from pathlib import Path
from audit_smt_rdl_v325 import Reject
from audit_smt_affine_conjunction_v328 import proposition,solve,test,META
SHA="91a1c814932f18327fd385ccac175ca85fce847c690fdcb4ba02c344096710c6"
PRE={"meti-tarski","sal","LassoRanker"}

def audit(path):
    if path.stat().st_size!=181483353:raise ValueError("archive size")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:raise ValueError("archive sha")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=META["QF_LRA"][0]:raise ValueError("archive md5")
    out=collections.defaultdict(collections.Counter);seen=collections.Counter()
    budget=1800
    shapes=set()
    p=subprocess.Popen(["zstd","-dc",str(path)],stdout=subprocess.PIPE)
    partial=None
    traversed=0
    try:
        with tarfile.open(fileobj=p.stdout,mode="r|") as ar:
            for i,f in enumerate(ar,1):
                traversed+=f.size
                if i>150000 or traversed>12*1024**3:
                    partial="bounded_tail";break
                q=f.name.split("/")
                if not f.isfile() or len(q)<4 or q[:2]!=["non-incremental","QF_LRA"] or not f.name.endswith(".smt2"):continue
                fam=q[2];seen[fam]+=1
                if fam in PRE or f.size>110000:continue
                c=out[fam]
                if c["sampled"]>=80:continue
                if budget==0:
                    partial="sample_cap";break
                budget-=1;c["sampled"]+=1
                try:
                    spec=proposition(ar.extractfile(f).read().decode(),fam,"QF_LRA")
                    r,label,n,steps=solve(spec)
                    c[r]+=1
                    if r in ("sat","unsat"):
                        c["label_match" if r==label else "label_mismatch"]+=1
                        if r=="unsat" and n>=3:
                            c["proof_support_ge3"]+=1
                            shapes.add((fam,len(spec[2]),len(spec[3]),n))
                except (Reject,UnicodeDecodeError) as e:
                    c[str(e) if isinstance(e,Reject) else "encoding"]+=1
        if not partial:
            for _ in iter(lambda:p.stdout.read(65536),b""):pass
            if p.wait()!=0:raise ValueError("incomplete archive")
    finally:
        if p.poll() is None:p.kill();p.wait()
    cnt=collections.Counter()
    for c in out.values():cnt.update(c)
    return {"source_sha256":SHA,"counts":cnt,"families":{k:v for k,v in out.items() if v},"seen":seen,
        "skipped_previous_families":sorted(PRE),"stream_stop":partial,"declared_payload_bytes":traversed,
        "distinct_proof_size_profiles":len(shapes),"self_checks":test(),"fit_admitted":False}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    test();a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")

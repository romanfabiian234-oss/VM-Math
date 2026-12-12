"""Fresh-process probe; import, frozen-input parse, bind and complete inference cost."""
import time
started=time.perf_counter_ns()
import argparse,hashlib,json,pathlib,resource
import numpy as np
import d12xa3_partition as D
p=argparse.ArgumentParser();p.add_argument('--inputs',type=pathlib.Path,required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--method',choices=['base','factor'],required=True);a=p.parse_args()
if a.method=='factor':import d12xs3_factor as F
raw=a.inputs.read_bytes();assert hashlib.sha256(raw).hexdigest()=='bbd0fbae8c765d74d872b87bc41748686a4be76548a3035f9ca0fd991e785d1d'
r=json.loads(raw.splitlines()[a.index]);name,B,n,m,x,s,zshape,zhex,oshape,ohex=r;z=np.frombuffer(bytes.fromhex(zhex),dtype='<f8').reshape(zshape);ok=np.frombuffer(bytes.fromhex(ohex),dtype='u1').reshape(oshape).astype(bool)
compute=time.perf_counter_ns();v=(D.infer(z,ok,n)if a.method=='base'else F.infer(z,ok,n));g=D.decode(z,ok,n);done=time.perf_counter_ns()
print(json.dumps({'case':a.index,'method':a.method,'profile':name,'B':B,'import_parse_compute_ms':(done-started)/1e6,'compute_with_bind_ms':(done-compute)/1e6,'peak_RSS_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'map_sha':hashlib.sha256(g[1].tobytes()).hexdigest(),'logZ_sum':float(v[0].sum())}))

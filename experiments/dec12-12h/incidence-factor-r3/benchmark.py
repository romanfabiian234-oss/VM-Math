"""Confirm fixed 9 cases after material freeze; no candidate adaptation."""
import argparse,datetime,hashlib,json,pathlib,statistics,subprocess,sys,time
import numpy as np
import d12xs3_factor as F
import d12xa3_partition as D
INPUTS=None;EXPECTED='bbd0fbae8c765d74d872b87bc41748686a4be76548a3035f9ca0fd991e785d1d'
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def measure(call):
 t=time.perf_counter_ns();v=call();return(time.perf_counter_ns()-t)/1e6,v

def main(out):
 start=stamp();assert hashlib.sha256(pathlib.Path(F.__file__).read_bytes()).hexdigest()=='6536f62a345a0cd6ab57b53f46bec5c7e82a36aa8d7fb74ab67d7084b32a2db4';assert hashlib.sha256(pathlib.Path(D.__file__).read_bytes()).hexdigest()=='b18f910d769cad1e2e11b1d2ab4384e9ee219ee17c0a80a81a3cefa5455dcc2c'
 inp=INPUTS;raw=inp.read_bytes();assert hashlib.sha256(raw).hexdigest()==EXPECTED;records=[json.loads(line)for line in raw.splitlines()];assert len(records)==9;answer=[];cold=[]
 for index,r in enumerate(records):
  name,B,n,m,x,s,zshape,zhex,oshape,ohex=r;z=np.frombuffer(bytes.fromhex(zhex),dtype='<f8').reshape(zshape);ok=np.frombuffer(bytes.fromhex(ohex),dtype='u1').reshape(oshape).astype(bool);setup,plan=measure(lambda:F.Layout(ok,n))
  def base():return D.infer(z,ok,n),D.decode(z,ok,n)
  def factor():return F.infer(z,ok,n,plan),D.decode(z,ok,n)
  a=base();b=factor();assert np.max(np.abs(a[0][0]-b[0][0]))<1e-11 and np.max(np.abs(a[0][1]-b[0][1]))<1e-11 and np.array_equal(a[1][1],b[1][1]);timing={'base':[],'factor':[]}
  for rnd in range(5):
   for arm in(('base','factor')if rnd%2==0 else('factor','base')):
    t,v=measure(base if arm=='base'else factor);timing[arm].append(t)
  med={k:statistics.median(v)for k,v in timing.items()};maxstate=max((1<<len(regs)for ids,free,groups in plan.groups for positions,regs in groups),default=1);scoped=maxstate<32 and B>=32
  answer.append({'case':index,'profile':name,'B':B,'states':maxstate,'scoped_before_confirmation':scoped,'warm_full_pipeline_ms':timing,'median_ms':med,'ratio':med['base']/med['factor'],'one_prepare_ms':setup,'warm_calls_to_amortize_setup':None if med['base']<=med['factor']else setup/(med['base']-med['factor'])})
 # Fixed cold cohort: each profile B1 andB256, both methods, 3 repeats, serial children.
 for rnd in range(3):
  for index in(0,2,3,5,6,8):
   for arm in(('base','factor')if rnd%2==0 else('factor','base')):
    t=time.perf_counter_ns();p=subprocess.run([sys.executable,'cold_probe.py','--inputs',str(inp),'--index',str(index),'--method',arm],capture_output=True,text=True);wall=(time.perf_counter_ns()-t)/1e6;assert p.returncode==0,p.stderr;v=json.loads(p.stdout);v['outer_process_wall_ms']=wall;cold.append(v)
 for index in(0,2,3,5,6,8):
  refs=[r for r in cold if r['case']==index];assert len({r['map_sha']for r in refs})==1
 coldsummary=[]
 for index in(0,2,3,5,6,8):
  q={'case':index}
  for arm in('base','factor'):
   rs=[r for r in cold if r['case']==index and r['method']==arm];q[arm]={key:statistics.median(r[key]for r in rs)for key in('outer_process_wall_ms','import_parse_compute_ms','compute_with_bind_ms','peak_RSS_kib')}
  coldsummary.append(q)
 scoped=[r for r in answer if r['scoped_before_confirmation']];assert len(scoped)==4;passed=all(r['ratio']>=1.1 for r in scoped)
 result={'route':'frozen_factorization_confirmation_no_candidate_change','generation':'r3','started_utc':start,'ended_utc':stamp(),'counts':{'warm_cases':9,'paired_rounds':5,'fresh_sequential_processes':len(cold),'scoped_warm_cases':len(scoped)},'input_sha':EXPECTED,'candidate_sha':hashlib.sha256(pathlib.Path(F.__file__).read_bytes()).hexdigest(),'scoped_gate_all4_ratio_atleast1p1':passed,'warm':answer,'cold':coldsummary,'cold_individual':cold,'limits':['screening preceded materialfreeze, this confirmation follows exact independentbytefreeze','all9casesreported; scope geometry maxstates<32 andB>=32 fixedbeforeconfirmation','CPU and full-pipeline crossover only, no universal speedup or readydeployment','cold includesnewprocess/import/parse/bind; parentwallseparatefromcomputewithbind','FP64tolerance notbitidentity, unchangedoriginalMAPtiebehavior','peakRSSisprocesshighwatermark notallocationproof','singlefixedcandidate/no timingtuning/refit/corpus']}
 out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k not in('warm','cold_individual')}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--threads',type=int,default=1);p.add_argument('--inputs',type=pathlib.Path,required=True);a=p.parse_args();INPUTS=a.inputs;main(a.out)

"""Opt-in shared-witness extension. Legacy VM-Math domain forwarding is lazy."""
import argparse,json,sys
from pathlib import Path
from d12s_witness_optin import minimum_shared_sum,normalize,fold,check_certificate
MAX_INPUT=24000

def strict_object(text):
 def pairs(items):
  x={}
  for k,v in items:
   if k in x:raise ValueError('duplicate JSON keys')
   x[k]=v
  return x
 x=json.loads(text,object_pairs_hook=pairs)
 keys={'board','row_domains','column_domains','groups','weights','domain_kind'}
 options={'state_budget','transition_budget','pattern_budget','flow_call_budget','require_certificate'}
 if not isinstance(x,dict)or not keys<=x.keys()or not x.keys()<=keys|options:raise ValueError('wrong JSON keys')
 return x

def solve(domain,text):
 if domain!='shared-witness':
  import vm_math_exact
  return vm_math_exact.solve(domain,text)
 out={'domain':domain,'status':'invalid'}
 try:
  if not isinstance(text,str)or len(text.encode('utf8'))>MAX_INPUT:raise ValueError('input size')
  x=strict_object(text);args=[x[k]for k in('board','row_domains','column_domains','groups','weights')];require=x.get('require_certificate',False)
  if type(require)is not bool:raise ValueError('certificate flag')
  if require:
   B,RS,CS,terms=normalize(*args,x['domain_kind'])
   if any(ds!=tuple(range(ds[0],ds[-1]+1))for ds in RS+CS):return dict(out,status='unsupported',reason='nonconvex optimality proof backend unavailable')
   R=[(ds[0],ds[-1])for ds in RS];C=[(ds[0],ds[-1])for ds in CS];z=fold(B,R,C,args[3],args[4],proof=True)
   if z['status']=='unsupported_crossing':return dict(out,status='unsupported',reason='crossing optimality proof backend unavailable')
   assert check_certificate(B,R,C,args[3],args[4],z)
   return dict(domain=domain,**z,certificate_verified=True)
  return dict(domain=domain,**minimum_shared_sum(*args,x['domain_kind'],**{k:x[k]for k in('state_budget','transition_budget','pattern_budget','flow_call_budget')if k in x}))
 except(ValueError,TypeError,KeyError,IndexError,RecursionError,UnicodeError,OverflowError)as e:return dict(out,reason=type(e).__name__+': '+str(e))
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--domain',required=True);p.add_argument('--input',type=Path);a=p.parse_args(argv)
 try:
  if a.input:
   with a.input.open('rb')as f:raw=f.read(MAX_INPUT+1)
  else:raw=sys.stdin.buffer.read(MAX_INPUT+1)
  z=solve(a.domain,raw.decode('utf8'))
 except(OSError,UnicodeError)as e:z=dict(domain=a.domain,status='invalid',reason=type(e).__name__)
 print(json.dumps(z,sort_keys=True));return int(z['status']in('invalid','unsupported'))
if __name__=='__main__':raise SystemExit(main())

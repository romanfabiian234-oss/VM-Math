"""Separate opt-in packed-state shared-witness entry point; no default changes."""
import argparse,json,sys
from pathlib import Path
import d12s_vm_math_optin as previous
from d12s_packed_dp import minimum_shared_sum
MAX_INPUT=previous.MAX_INPUT

def solve(domain,text):
 if domain!='shared-witness':return previous.solve(domain,text)
 out=dict(domain=domain,status='invalid')
 try:
  if not isinstance(text,str)or len(text.encode('utf8'))>MAX_INPUT:raise ValueError('input size')
  x=previous.strict_object(text);require=x.get('require_certificate',False)
  if type(require)is not bool:raise ValueError('certificate flag')
  # Exact interval flow/mincut proof producer/checker is unchanged.
  if require:return previous.solve(domain,text)
  args=[x[k]for k in('board','row_domains','column_domains','groups','weights')]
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

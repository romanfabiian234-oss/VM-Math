"""Run with Python standard library only, from an isolated seven-file opt-in bundle."""
import copy,itertools,json,subprocess,sys,unittest
from pathlib import Path
from d12s_witness_optin import fold,check_certificate,singleton
from d12s_packed_dp import minimum_shared_sum
from d12s_packed_cli import solve
HERE=Path(__file__).resolve().parent
class WitnessRegression(unittest.TestCase):
 def test_nonconvex_not_convexified(self):
  z=minimum_shared_sum([[2,2]],[[0,2]],[[0,1],[0,1]],[[0]],[1],'set')
  self.assertEqual((z['status'],z['value']),('exact',0))
  z=minimum_shared_sum([[1,2]],[[0,2]],[[0,1],[0,1]],[[0]],[1],'set')
  self.assertEqual(z['value'],2)
 def test_resource_unknown_not_infeasible(self):
  x=dict(board=[[2]*3 for _ in range(6)],row_domains=[[0,2,3]]*6,column_domains=[[0,1,3,6]]*3,groups=[[0,1,2]],weights=[1],domain_kind='set',pattern_budget=8)
  z=solve('shared-witness',json.dumps(x));self.assertEqual(z['status'],'bounded_unknown');self.assertIsNone(z['upper']);self.assertIsNone(z.get('value'));self.assertEqual(z['lower'],0)
 def test_exponential_singleton_loop_removed(self):
  G=[list(g)for g in itertools.combinations(range(7),3)];z=singleton([[2]*4 for _ in range(7)],[(1,2)]*7,[(0,7)]*4,G,[1]*35)
  self.assertEqual(z['flow_calls'],35);self.assertLessEqual(z['lower'],z['upper'])
 def test_tie_fallback_fixture(self):
  x=json.loads((HERE/'d12s_tie_regression.json').read_text());want=json.loads((HERE/'d12s_repro_expected.json').read_text())['tie_regression'];z=solve('shared-witness',json.dumps(x))
  self.assertEqual(z['value'],want['value']);self.assertEqual(z['backend'],want['backend'])
 def test_independent_certificate(self):
  B=[[2,2],[2,2]];R=[(1,1)]*2;C=[(1,1)]*2;G=[[0,1]];W=[3];z=fold(B,R,C,G,W,proof=True);self.assertTrue(check_certificate(B,R,C,G,W,z));self.assertEqual(z['value'],0)
  q=copy.deepcopy(z);q['certificate']['cost']+=1;self.assertFalse(check_certificate(B,R,C,G,W,q))
  changed=[[1,1],[2,2]];self.assertFalse(check_certificate(changed,R,C,G,W,z))
 def test_infeasible_certificate(self):
  B=[[1,1]];R=[(0,0)];C=[(0,1)]*2;G=[[0]];W=[1];z=fold(B,R,C,G,W,proof=True);self.assertEqual(z['status'],'infeasible');self.assertTrue(check_certificate(B,R,C,G,W,z))
 def test_extreme_schema_refusals(self):
  for text in ('['*11000+'0'+']'*11000,'\ud800','{"board":1,"board":2}',' '*24001):
   self.assertEqual(solve('shared-witness',text)['status'],'invalid')
 def test_declared_proof_size_does_not_allocate(self):
  from d12s_witness_optin import verify_network
  p=dict(kind='optimal',n=10**100,s=0,t=1,want=0,sent=0,edges=[],cost=0,potentials=[])
  self.assertFalse(verify_network(p))
  p=dict(kind='mincut',n=10**100,s=0,t=1,want=1,sent=0,edges=[],cut=[0])
  self.assertTrue(verify_network(p))  # Sparse check is valid even with isolated abstract nodes.
  B=[[2]];R=[(0,1)];C=[(0,1)];G=[[0]];W=[1];z=fold(B,R,C,G,W,proof=True);z['certificate']['n']=10**100
  self.assertFalse(check_certificate(B,R,C,G,W,z))
 def test_cli(self):
  x=dict(board=[[1,2]],row_domains=[[0,2]],column_domains=[[0,1],[0,1]],groups=[[0]],weights=[1],domain_kind='set');run=subprocess.run([sys.executable,'-B',str(HERE/'d12s_packed_cli.py'),'--domain','shared-witness'],input=json.dumps(x),text=True,capture_output=True,cwd=HERE)
  self.assertEqual(run.returncode,0,run.stderr);self.assertEqual(json.loads(run.stdout)['value'],2)
if __name__=='__main__':unittest.main(verbosity=2)

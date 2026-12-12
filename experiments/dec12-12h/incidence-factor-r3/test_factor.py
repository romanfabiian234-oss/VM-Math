import json,hashlib,unittest
import numpy as np
import d12xs3_factor as F
import d12xa3_partition as D
import make_inputs as G
class Tests(unittest.TestCase):
 def test_exact_inputs_and_all_nine_regimes(self):
  raw=b''.join(G.records());self.assertEqual(len(raw),2061117);self.assertEqual(hashlib.sha256(raw).hexdigest(),'bbd0fbae8c765d74d872b87bc41748686a4be76548a3035f9ca0fd991e785d1d')
  for line in raw.splitlines():
   name,B,n,m,x,s,zs,zh,os,oh=json.loads(line);z=np.frombuffer(bytes.fromhex(zh),dtype='<f8').reshape(zs);ok=np.frombuffer(bytes.fromhex(oh),dtype='u1').reshape(os).astype(bool);a,b=F.infer(z,ok,n);r,t=D.infer(z,ok,n);self.assertLess(float(np.max(np.abs(a-r))),1e-11);self.assertLess(float(np.max(np.abs(b-t))),1e-11)
 def test_general_incidence_not_value_assertion(self):
  ok=np.zeros((2,8,6),dtype=bool);ok[:,:,:3]=True;ok[:,2:,3]=True;ok[:,4:,4]=True;ok[:,6:,5]=True;ok[1,6:,3]=False;z=np.zeros(ok.shape);a,b=F.infer(z,ok,3);r,t=D.infer(z,ok,3);self.assertTrue(np.allclose(a,r,atol=1e-12));self.assertTrue(np.allclose(b,t,atol=1e-12))
 def test_orphaned_register(self):
  ok=np.zeros((1,6,5),dtype=bool)
  for t,j in enumerate((0,0,3,0,3,0)):ok[0,t,j]=True
  with self.assertRaises(ValueError):F.infer(np.zeros(ok.shape),ok,3)
 def test_binding_scope(self):
  ok=np.zeros((1,2,3),dtype=bool);ok[:]=True;plan=F.Layout(ok,3);other=ok.copy();other[0,0,0]=False
  with self.assertRaises(ValueError):F.infer(np.zeros(ok.shape),other,3,plan)
if __name__=='__main__':unittest.main()

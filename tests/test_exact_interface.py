import json
import subprocess
import sys
import unittest

from vm_math_exact import solve


class ExactInterfaceTest(unittest.TestCase):
    def test_arithmetic_exact_and_refusal(self):
        self.assertEqual(solve('arithmetic','(2/3 + 1/6) * 9')['value'],'15/2')
        self.assertEqual(solve('arithmetic','An unknown financial expression')['status'],'unsupported')

    def test_strict_exact_json_and_output_schema(self):
        q='{"size":2,"swaps":[[0,1,"2/3"]],"query":[0,1],"condition":{"index":1,"origin":1}}'
        result=solve('swap-origins',q)
        self.assertEqual(result['evidence'],'1/3')
        self.assertEqual(result['outcomes'],[{'origins':[0,1],'probability':'1'}])
        self.assertEqual(solve('swap-origins',q.replace('"size":2','"size":2,"size":4'))['status'],'unsupported')
        self.assertEqual(solve('swap-origins',q.replace('"2/3"','0.5'))['status'],'unsupported')

    def test_exact_affine_input_and_unknown(self):
        raw=json.dumps(dict(initial={'Ada':'7/2','Bea':'1/4'},
                            events=["Only Bea's balance changes; its new balance is unknown."],
                            query='Ada'))
        self.assertEqual(solve('affine-balance',raw)['minimum'],'7/2')
        self.assertEqual(solve('affine-balance',raw.replace('"query": "Ada"','"query": "Bea"'))['status'],'range')

    def test_process_returns_valid_json_and_exit_code(self):
        cmd=[sys.executable,'vm_math_exact.py','--domain','arithmetic']
        proc=subprocess.run(cmd,input='1 / 3',text=True,capture_output=True,check=True)
        self.assertEqual(json.loads(proc.stdout)['value'],'1/3')
        bad=subprocess.run(cmd,input='x'*25000,text=True,capture_output=True)
        self.assertEqual(bad.returncode,1)
        self.assertEqual(json.loads(bad.stdout)['status'],'unsupported')

    def test_logic_has_proof_witness_or_a_disclosed_boundary(self):
        q=lambda c,g: solve('logic-proof',json.dumps(dict(context=c,query=g)))
        a=q('Every dog is large. Ada is not large.','Prove: Ada is not a dog.')
        self.assertEqual((a['status'],a['verified']),('proved',True))
        b=q('Ada is a dog. Ada is not a dog.','Prove: Ada is blue.')
        self.assertEqual((b['status'],b['verified']),('inconsistent',True))
        c=q('Ada is a dog.','Prove: Bea is a dog.')
        self.assertEqual((c['status'],c['verified']),('undetermined',True))

    def test_open_world_mode_does_not_use_classical_contraposition(self):
        x=json.dumps(dict(context='If someone is cold then they are furry. Erin is not furry.',
                          query='Erin is cold.'))
        q=solve('logic-owa',x)
        self.assertEqual((q['status'],q['checked_proof']),('unknown',False))
        p=solve('logic-owa',x.replace('Erin is cold.','Erin is furry.'))
        self.assertEqual((p['status'],p['checked_proof']),('refuted',True))

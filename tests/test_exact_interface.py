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

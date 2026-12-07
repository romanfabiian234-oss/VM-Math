import unittest
from percent_chain import solve


class PercentChain(unittest.TestCase):
    def test_different_bases_forward_and_inverse(self):
        c=((-20,'current'),(20,'either'))
        for r in (solve(c,100),solve(c,96,known='final')):
            self.assertEqual((r.status,r.values),('ambiguous',(96,100)))

    def test_negative_intermediate_rules_out_one_reading(self):
        r=solve(((-80,'current'),(-50,'either')),100)
        self.assertEqual((r.status,r.values),('proved',(10,)))

    def test_zero_final_is_not_zero_original(self):
        c=((-100,'initial'),(30,'current'))
        self.assertEqual(solve(c,0,known='final').status,'unidentified_positive')
        self.assertEqual(solve(c,12,known='final').status,'inconsistent')

    def test_input_and_limits(self):
        for a,c in ((100,((20.0,'current'),)),(0,((20,'current'),))):
            with self.assertRaises(ValueError):
                solve(c,a)
        self.assertEqual(solve(((25,'either'),(30,'either')),100,cap=1).status,'resource_bound')

    def test_cli_schema_and_decimal(self):
        from vm_math_exact import solve as interface
        cmd=lambda s:interface("percent-chain",s)
        self.assertEqual(cmd('{"amount":20,"stages":[["2.5","current"]]}')["possible"],["41/2"])
        self.assertEqual(cmd('{"amount":20,"stages":[[2.5,"current"]]}')["status"],"unsupported")
        self.assertEqual(cmd('{"amount":20,"stages":[[5,"from-context"]]}')["status"],"unsupported")

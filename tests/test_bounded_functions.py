import unittest
from fractions import Fraction as Q

from bounded_functions import Scope, solve
from expression_eval import Unsupported, execute, parse


class BoundedFunctionsTests(unittest.TestCase):
    def test_constant_capture_and_composition(self):
        q=("Let a = 1/3. Let f(t) = a+t**2. Let g(v) = f(v)+v. "
           "Let b be g(2). Solve x+b = 7 for x.")
        answer,proof=solve(q,True)
        self.assertEqual(answer,Q(2,3))
        self.assertEqual(proof[1],{"step":2,"function":"f","argument":"t"})
        with self.assertRaises(Unsupported):
            solve(q,False)

    def test_no_recursion_forward_calls_or_rebinding(self):
        for prefix in ("Let f(t) = f(t-1).","Let f(t) = g(t).","Let f(f) = 1.",
                       "Let f(t) = t. Let f = 5.","Let f(t) = t. Suppose f = 5."):
            with self.subTest(prefix=prefix), self.assertRaises(Unsupported):
                solve(prefix+" Solve x = 1 for x.",True)

    def test_parser_requires_allowlisted_positional_calls_and_interpreter(self):
        for q in ("f(1,2)","f()","f(a=2)", "f.call(2)","g(1)"):
            with self.subTest(q=q), self.assertRaises(Unsupported):
                parse(q,functions={"f"})
        with self.assertRaises(Unsupported):
            execute(parse("f(1)",functions={"f"}),Q)

    def test_branching_closures_respect_call_budget(self):
        s=Scope()
        s.declare("Let a(t) = t+1",{},"x")
        for new,last in zip("bcdefg","abcdef"):
            s.declare(f"Let {new}(t) = {last}(t)+{last}(t)",{},"x")
        self.assertEqual(s.evaluate("c(2)",{}),12)
        with self.assertRaisesRegex(Unsupported,"function_budget"):
            s.evaluate("g(2)",{})

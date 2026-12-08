from pathlib import Path
from unittest.mock import patch
import unittest

from experimental_linear_equation import demo

ROOT=Path(__file__).resolve().parents[1]/"checkpoints"
CP=ROOT/"neural-linear-route-v2-37-step400.npz"


class LinearRouteTest(unittest.TestCase):
    def test_status_and_checkable_certificate_without_exact_oracle(self):
        v=[["right","x",1,1],["left","constant",-2,1],["left","x",3,1],["right","constant",2,1]]
        with patch("train_linear_route.Fraction",side_effect=AssertionError("offline only")):
            a=demo(ROOT,CP,v,16)
            v[2][2]=1
            b=demo(ROOT,CP,v,16)
            v[1][2]=2
            c=demo(ROOT,CP,v,16)
        self.assertEqual((a["status"],a["certificate"],a["solution"]),("unique",{"A":[2,1],"B":[4,1]},[2,1]))
        self.assertEqual((b["status"],b["certificate"],b["solution"]),("none",{"A":[0,1],"B":[4,1]},None))
        self.assertEqual((c["status"],c["certificate"],c["solution"]),("all",{"A":[0,1],"B":[0,1]},None))

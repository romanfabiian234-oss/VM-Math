"""Exact evidence, not just matching residues or archive hashes."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from learned_masked_polynomial_field_sieve import load_field_tables,solve_field_sieve


TABLE="neural-masked-field-cells-v1-37-step32-tables.npz"
TABLE_SHA="c5022b107537011bf8663ae13df7db1b99c50f9d540d6dd37b7ad6303243fa94"
STACK=Path(__file__).resolve().parents[1]/"checkpoints"


def row(skeleton,choices,x,y):
    return dict(skeleton=skeleton,choices=list(choices),observations=[dict(x=x,y=y)])


class FieldAttestationAdversarialTest(unittest.TestCase):
    def test_self_consistent_archive_hash_does_not_attest_forged_in_range_cell(self):
        source=STACK/TABLE
        self.assertEqual(sha256(source.read_bytes()).hexdigest(),TABLE_SHA)
        with np.load(source,allow_pickle=False) as archive:
            arrays={k:archive[k].copy() for k in archive.files}
        # Deliberately retain format, shape, dtype, inventory, metadata and
        # valid range; only the addition cell (3+4 mod 17) is now wrong.
        self.assertEqual(int(arrays["p17_ops"][0,3,4]),7)
        arrays["p17_ops"][0,3,4]=8
        with TemporaryDirectory() as path:
            out=Path(path)/"self_consistent_but_false.npz"
            np.savez_compressed(out,**arrays)
            forged=sha256(out.read_bytes()).hexdigest()
            self.assertNotEqual(forged,TABLE_SHA)
            with self.assertRaisesRegex(ValueError,"exhaustive field cell attestation failed for F17"):
                load_field_tables(out,forged)


class FieldSieveAdversarialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from audit_adaptive_rational_input import load_stack

        cls.tables=load_field_tables(STACK/TABLE,TABLE_SHA)
        _,cls.backend,cls.routes,*_=load_stack(STACK,37)

    def solve(self,fixture):
        return solve_field_sieve(fixture,self.backend,self.routes,self.tables,observation_limit=1)

    def test_both_denominator_residues_zero_skips_both_fields_without_pruning(self):
        # Only + gets 528/527; neither modular field has an inverse of 527.
        z=self.solve(row("(x @0 1)","+-*","1/527","528/527"))
        self.assertEqual((z["status"],z["answers"]),("unique",[["+"]]),z)
        p=z["proof"]
        self.assertEqual((p["skipped_field_passes"],p["field_passes"],p["sound_eliminations"],
                          p["survivor_count"],p["exact_count"]),(2,0,0,3,3))
        self.assertEqual([(a["prime"],a["eliminated"],a["skipped"]) for a in p["passes"]],
                         [(17,0,"zero_denominator_residue"),(31,0,"zero_denominator_residue")])

    def test_zero_denominator_in_only_source_or_only_target_skips_correct_prime(self):
        a=self.solve(row("(x @0 0)","+-*","1/17","0"))
        self.assertEqual((a["status"],a["answers"]),("unique",[["*"]]),a)
        self.assertEqual([(p["prime"],p["skipped"]) for p in a["proof"]["passes"]],
                         [(17,"zero_denominator_residue"),(31,None)])
        # 1/31 = 11 modulo 17, so the F17 match survives to the F31
        # denominator guard. 11 cannot equal the stated target over Q.
        b=self.solve(row("(x @0 1)","+","10","1/31"))
        self.assertEqual((b["status"],b["answers"]),("none",[]),b)
        self.assertEqual([(p["prime"],p["skipped"]) for p in b["proof"]["passes"]],
                         [(17,None),(31,"zero_denominator_residue")])
        self.assertEqual((b["proof"]["sound_eliminations"],b["proof"]["exact_count"]),(0,1))

    def test_matching_both_fields_is_not_an_exact_witness(self):
        # + gives 5 (not 532), but 532−5=17*31; wrong candidates can
        # survive the complete field sieve and must still be rejected.
        w=self.solve(row("(x @0 2)","+*","3","532"))
        self.assertEqual((w["status"],w["answers"]),("none",[]),w)
        self.assertEqual((w["proof"]["field_passes"],w["proof"]["sound_eliminations"],
                          w["proof"]["survivor_count"],w["proof"]["exact_count"]),(2,1,1,1))
        # Conversely, different exact vectors with ties remain distinct;
        # multiplication's zero residue doesn't make it a third witness.
        z=self.solve(row("(x @0 0)","+-*","527","527"))
        self.assertEqual((z["status"],z["answers"]),("ambiguous",[["+"],["-"]]),z)
        self.assertEqual((z["proof"]["sound_eliminations"],z["proof"]["exact_count"]),(0,3))

    def test_runtime_accepts_only_the_attested_immutable_tape(self):
        tape = {p: dict(self.tables[p]) for p in (17,31)}
        z = solve_field_sieve(row("(x @0 1)","+-*","2","3"),self.backend,self.routes,tape)
        self.assertEqual((z["status"],z["reason"],z["answers"]),
                         ("refused","unattested_field_cell_tape",[]),z)
        with self.assertRaises(TypeError):
            self.tables[17]["ops"] = tape[17]["ops"]
        with self.assertRaises(ValueError):
            self.tables[17]["ops"].setflags(write=True)

    def test_extra_uses_observations_after_skipped_prefix(self):
        fixture = dict(skeleton="(x @0 1)",choices=["+","-","*"],observations=[
            {"x":"1/527","y":"1/527"},{"x":"2/527","y":"2/527"},{"x":"7","y":"7"}])
        z=solve_field_sieve(fixture,self.backend,self.routes,self.tables,extra_if_above=1,
                            merge_survivors=True)
        self.assertEqual((z["status"],z["answers"]),("unique",[["*"]]),z)
        self.assertEqual((z["proof"]["extra_applied"],z["proof"]["exact_count"]),(1,1),z)

    def test_extra_same_residue_incompatible_target_proves_inconsistency(self):
        fixture = dict(skeleton="(x @0 0)",choices=["+","-","*"],observations=[
            {"x":"2","y":"2"},{"x":"2","y":"2"},{"x":"19","y":"3"}])
        z=solve_field_sieve(fixture,self.backend,self.routes,self.tables,extra_if_above=0)
        self.assertEqual((z["status"],z["answers"]),("none",[]),z)
        self.assertEqual((z["proof"]["residue_conflicts"],z["proof"]["exact_count"]),(1,0),z)

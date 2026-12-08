import json
from pathlib import Path
import tempfile
import unittest

from experiments.cpu_parallel.data.generate import ASK, BODY, FAMILIES, generate
from learned_gsm_baseline import Q, UNK, tokens
from learned_trace_planner import MENTIONS, OPS
from paired_pointer_corpus import _decode_story, load
from train_constant_planner import CORE


def fixture(family, i, j, answers):
    values = dict(x="Ari", y="Bo", a=7, b=9, c=13, d=11)
    body = BODY[family][i].format(**values)
    queries = [dict(question=f"{body} {text.format(**values)}", answer=f"#### {answers[k]}")
               for k, text in enumerate(ASK[family][j])]
    return dict(family=FAMILIES[family], body_style=i, question_style=j,
                queries=list(reversed(queries)))


class PairedPointers(unittest.TestCase):
    def test_reversed_wire_order_uses_actual_semantic_slots(self):
        story = fixture(0, 1, 0, (16, 2))
        decoded = _decode_story(story, {}, (), "train", 51)
        (features, second), (other, first) = decoded
        self.assertEqual((second["goal"], first["goal"]), (1, 0))
        self.assertEqual((second["story_index"], first["story_index"]), (51, 51))
        self.assertEqual(features[2], [(OPS["sub"], (0,), (1,))])
        self.assertEqual(other[2], [(OPS["add"], (2,), (3,))])
        self.assertEqual(features[0], [Q] + [UNK]*len(tokens(second["question"])))

    def test_non_operand_spelled_mentions_keep_positions_aligned(self):
        p, q = _decode_story(fixture(1, 2, 0, (63, 143)), {}, (), "held", 0)
        self.assertEqual(p[0][2], [(OPS["mul"], (3,), (4,))])
        self.assertEqual(q[0][2], [(OPS["mul"], (1,), (2,))])
        self.assertEqual(len(p[0][1]), 5)

    def test_intermediates_and_constant_semantics(self):
        total, packed = _decode_story(fixture(2, 1, 0, (63, 76)), {}, (), "train", 0)
        self.assertEqual(total[0][2], [(OPS["mul"], (1,), (2,)), (OPS["add"], (CORE,), (0,))])
        self.assertEqual(packed[0][2], [(OPS["mul"], (1,), (2,))])
        geo = fixture(3, 2, 0, (63, 32))
        doubled = _decode_story(geo, {}, (), "held", 0)[0][0][2]
        const = _decode_story(geo, {}, (4, 2, 9), "held", 0)[0][0][2]
        self.assertEqual(doubled, [(OPS["add"], (1,), (2,)), (OPS["add"], (CORE,), (CORE,))])
        self.assertEqual(const, [(OPS["add"], (1,), (2,)), (OPS["mul"], (CORE,), (MENTIONS+1,))])

    def test_every_template_validates_on_original_generator(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            generate(70301, 1, temp)
            count = 0
            for split in ("train", "held"):
                for line in (temp / f"{split}.jsonl").read_text().splitlines():
                    self.assertEqual(len(_decode_story(json.loads(line), {}, (2,), split, count)), 2)
                    count += 1
                with self.assertRaisesRegex(ValueError, "digest"):
                    load(temp, [], [2], split)
            self.assertEqual(count, 36)

    def test_reject_wrong_arithmetic_and_wrong_split(self):
        scene = fixture(3, 0, 0, (63, 31))
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            _decode_story(scene, {}, (2,), "train", 0)
        with self.assertRaisesRegex(ValueError, "split"):
            _decode_story(scene, {}, (2,), "held", 0)

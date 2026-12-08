from collections import Counter
import unittest

from neural_language_masks import pair


class MaskMatchTest(unittest.TestCase):
    def test_matches_targets_word_bag_and_nonlexical_alignment(self):
        w=("<question>","the","three","yellow","flowers","cost","18","dollars","while","a",
           "blue","bucket","holds","12","flowers","which","item","costs","more","?")
        real,control,target=pair(w,37,2,17)
        self.assertEqual((real,control,target),pair(w,37,2,17))
        self.assertEqual(Counter(real),Counter(control))
        self.assertNotEqual(real,control)
        expected=[(i,w[i]) for i,x in enumerate(real) if x=="<masked>"]
        self.assertEqual(list(target),expected)
        self.assertEqual([i for i,x in expected],[i for i,x in enumerate(control) if x=="<masked>"])
        self.assertTrue(all(real[i]==control[i]==w[i] for i in (0,2,6,9,13,19)))

    def test_does_not_silently_mask_numbers(self):
        with self.assertRaisesRegex(ValueError,"too few lexical"):
            pair(("one","two","three","four","five","six","7","?"),37,2,17)

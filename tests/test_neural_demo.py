import unittest


class NeuralDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vm_math_neural_demo import DIGIT,DIGIT_SHA
        from vm_neural_grounded_pipeline import load_executor
        cls.digit=load_executor(DIGIT,expected_sha256=DIGIT_SHA)

    def test_explicit_three_step_neural_composition(self):
        from vm_math_neural_demo import direct
        d=direct([20,5,2,3],[0,'-',1,'*',2,'+',3],self.digit)
        self.assertEqual((d['status'],d['answer'],d['intermediates']),('ok',33,[15,30,33]))
        self.assertEqual(d['learned_steps'],3)
        self.assertFalse(d['exact_fallback'])

    def test_reuse_and_unsupported_text_refuse(self):
        from vm_math_neural_demo import candidate,direct
        bad=direct([20,5,2],[0,'-',1,'+',1],self.digit)
        self.assertEqual((bad['status'],bad['reason']),('invalid','reused_visible_pointer'))
        bad=candidate('A class added 2.5 and 3.')
        self.assertEqual(bad['status'],'refused')
        self.assertIsNone(bad['answer'])

    def test_raw_candidate_can_be_wrong(self):
        from vm_math_neural_demo import candidate
        text='A desk held 20 labels and received 5 labels. A clerk removed 2 labels. How many labels remained?'
        d=candidate(text,executor=self.digit)
        self.assertEqual(d['status'],'candidate')
        self.assertTrue(d['candidate_only'])
        self.assertEqual(d['actual_recurrent_steps'],2)
        self.assertEqual(d['answer'],27)
        self.assertNotEqual(d['answer'],23)
        self.assertFalse(d['exact_fallback'])

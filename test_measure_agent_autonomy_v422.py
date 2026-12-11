import unittest
from measure_agent_autonomy_v422 import calculate,subtract

def note(t,event,i='x',**more):
    return dict(t=t,event=event,id=i,**more)
def run(t,event,j='j'):
    return dict(time_unix=t,event=event,job=j)

class TestMeasurement(unittest.TestCase):
    def test_merge_and_subtract_waits(self):
        self.assertEqual(subtract(0,10,[(1,4),(3,6),(8,12)]),[(0,1),(6,8)])
    def test_work_compute_overlap_and_passive_wait(self):
        n=[note(1,'wake'),note(2,'tool_wait_start'),note(7,'tool_wait_end'),note(9,'pre_final',reason='done')]
        x=calculate(n,[run(2,'start'),run(7,'complete'),run(6,'start','y'),run(8,'complete','y')],0,10)
        self.assertEqual(x['agent_observed_envelope_s'],3)
        self.assertEqual(x['explicit_agent_wait_s'],5)
        self.assertEqual(x['closed_worker_union_s'],6)
        self.assertEqual(x['overlap_s'],1)
        self.assertEqual(x['coverage_union_s'],8)
        self.assertEqual(x['gap_duration_s'],2)
    def test_clipping_and_no_inferred_exit(self):
        n=[note(-2,'wake'),note(7,'decision'),note(10,'pre_final',reason='done')]
        x=calculate(n,[run(-1,'start'),run(2,'complete'),run(5,'start','y'),run(6,'interruption_unrecoverable','y')],0,8)
        self.assertEqual(x['agent_observed_envelope_s'],7)
        self.assertEqual(x['closed_worker_union_s'],2)
        self.assertEqual(x['no_exact_end_jobs'],['y'])
        self.assertEqual(x['agent_envelopes'][0]['termination'],'no_authoritative_end_only_last_marker')
    def test_unrelated_activity_not_joined(self):
        x=calculate([note(1,'decision','own-other')],[],0,10)
        self.assertEqual(x['agent_observed_envelope_s'],0)
        self.assertEqual(x['gap_duration_s'],10)

if __name__=='__main__':unittest.main()

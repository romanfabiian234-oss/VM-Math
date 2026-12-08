from unittest import TestCase
from audit_dag_search_ceiling_v85 import proposals

class SearchCeiling(TestCase):
    def test_partial_steps_and_connected_result(self):
        r0,r1,r2,p0 = ('raw',0),('raw',1),('raw',2),('step',0)
        p=[[(0.,('add',r0,r1))],
           [(-0.1,('sub',r1,r2)),(-0.3,('sub',p0,r2)),(-0.4,('mul',r2,p0))]]
        stop=[(0.,-8.),(-8.,0.)]
        self.assertEqual(proposals(p,stop,1),[])
        self.assertEqual(proposals(p,stop,2)[0],('sub',('add',('number',0),('number',1)),('number',2)))
        self.assertEqual(len(proposals(p,stop,4)),2)

    def test_commutativity_is_deduplicated(self):
        r0,r1,p0=('raw',0),('raw',1),('step',0)
        p=[[(0.,('add',r0,r1)),(0.,('add',r1,r0))],[(0.,('add',r0,p0)),(0.,('add',p0,r0))]]
        self.assertEqual(len(proposals(p,[(0.,-8.),(-8.,0.)],4)),1)

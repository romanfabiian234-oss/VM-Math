import unittest
from d12xar_yard_offsets import candidates

class YardOffsets(unittest.TestCase):
    def check(self,s,expected):
        entries=candidates(s)
        self.assertEqual([r.value for r in entries],expected)
        self.assertEqual(len({r.begin for r in entries}),len(expected))
        for r in entries:
            self.assertEqual(s[r.begin:r.end],str(r.value))
            self.assertLessEqual(r.end,r.unit_start)
            self.assertIn(s[r.unit_start:r.unit_end].lower(),('yard','yards','yd','yds','yarder','yarders'))
        return entries
    def test_entities(self):
        for space in ('&#160;','&#xA0;','&nbsp;','&#0160;','\xa0',' '):
            r,=self.check('⚑ Rémi gained 35'+space+'YARDS.',[35]);self.assertEqual(r.begin,len('⚑ Rémi gained '))
    def test_explicit(self):
        self.check('A 38-yarder, a 7‑yard pass, a 2 yds gain, two 13-yarders.',[38,7,2,13])
        self.check('The 14-yard line is not a scoring event.',[14])
    def test_coordinated(self):
        for s in ('caught on an 8 and a 12-yard TD pass','made an 8 and a 12-yard field goal','passes of 8 and 12 yards','field goals from 8 and 12 yds','8- and 12-yard rushes'):
            a,b=self.check(s,[8,12]);self.assertEqual((a.unit_start,a.unit_end),(b.unit_start,b.unit_end))
        self.check('kicked a 27 and a 27-yard field goal',[27,27])
    def test_ambiguous(self):
        for s in ('8 and 12','at 8 and 12','week 8 and 12','3rd and 8 and 12','led 8 and 12','score 8 and 12','4:08 and 12','made 8 and 12'):
            self.check(s+' yards',[12])
        self.check('At 9 and a 12-yard field goal',[12])
        self.check('score 3-8 and a 12-yard field goal',[12])
        self.check('A pair of 37-yard field goals',[37])
    def test_refuse(self):
        self.check('3.5 yards; 12,345 yards; −8 yards; 4-6 yards; 03 yards; 1000 yards',[])
        self.check('unrecognized 24&fake;yards, #10 yards',[])
        for bad in (None,0,b'8 yards'):
            with self.assertRaises(TypeError):candidates(bad)

if __name__=='__main__':unittest.main()

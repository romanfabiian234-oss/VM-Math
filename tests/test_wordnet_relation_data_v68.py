import gzip
import io
import unittest

import vm_wordnet_relation_data_v68 as m


class WordNetV68(unittest.TestCase):
    def test_declared_internal_entity_refused(self):
        stream=io.BytesIO(gzip.compress(b'<!DOCTYPE LexicalResource [<!ENTITY a "x">]>'))
        with self.assertRaises(ValueError):
            m._Guard(stream).read(1000)

    def test_native_pair_guards_including_direct_relations(self):
        senses={'a':{'s1'},'b':{'s1'},'c':{'s2'},'d':{'s3'},'e':{'s4'}}
        adjacency={'s1':{'s2'},'s2':{'s1'}}
        explicit={('a','d')}
        positives={('a','b'):{'n'}}
        self.assertTrue(m._native('b','a',senses,adjacency,explicit,positives))
        self.assertTrue(m._native('a','c',senses,adjacency,explicit,positives))
        self.assertTrue(m._native('d','a',senses,adjacency,explicit,positives))
        self.assertFalse(m._native('a','e',senses,adjacency,explicit,positives))

    @unittest.skipUnless(m.SOURCE_PATH.is_file(),'pinned official gzip not installed locally')
    def test_pinned_small_cohorts_are_word_disjoint_and_no_native_negatives(self):
        train=m.training_rows(37,48)
        dev=m.development_rows(37,48)
        allv=lambda rows:{w for r in rows for w in (r['left'],r['right'])}
        self.assertFalse(allv(train)&allv(dev))
        senses,relations,lex,pos,_,pools,_=m._index(str(m.SOURCE_PATH.resolve()))
        for rows in (train,dev):
            self.assertEqual(len({m._pair(r['left'],r['right']) for r in rows}),96)
            for a,b in zip(rows[::2],rows[1::2],strict=True):
                self.assertEqual((a['parent'],a['pos'],a['label']),(b['parent'],b['pos'],1))
                self.assertEqual(b['label'],0)
                self.assertEqual(len(allv([a])&allv([b])),1)
                self.assertIn(m._pair(a['left'],a['right']),pos)
                self.assertFalse(m._native(b['left'],b['right'],senses,relations,lex,pos))
                self.assertTrue(allv([a,b])<=pools[a['pos']])

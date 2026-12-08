import io
import unittest
import zipfile

from stow_exact_restoration_copies import create,digest,unpack


class ExactRestorationCopyTests(unittest.TestCase):
    def test_same_tensors_different_serialization_exact(self):
        def blob(prefix,extra):
            sink=io.BytesIO()
            with zipfile.ZipFile(sink,'w',compression=zipfile.ZIP_STORED) as w:
                w.writestr(prefix+'/meta',extra)
                w.writestr(prefix+'/data/1',bytes(range(256))*8)
                w.writestr(prefix+'/data/2',b'12345'*1200)
            return sink.getvalue()
        base=blob('native','metadata shorter')
        raw=blob('restored','metadata that records a different generation step')
        self.assertNotEqual(base,raw)
        records,reused=create(raw,base)
        m=dict(schema='vm-math-exact-restoration-copy-v1',base_sha256=digest(base),
               archived_size=len(raw),archived_sha256=digest(raw),entries=records)
        self.assertGreater(reused,8000)
        self.assertEqual(unpack(m,base),raw)
        with self.assertRaises(ValueError):
            unpack(m,base+b'not pinned')

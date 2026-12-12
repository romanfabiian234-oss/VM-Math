"""New synthetic fixtures only. No learned weights or corpus material."""
import hashlib,lzma,unittest
from dataclasses import replace
import numpy as np
import d12xar_fixture_pair as C

def sha(s):return hashlib.sha256(s).hexdigest()
def build(d,n=320):
    keys={('X','u',-32768,'β'):0, ('Y','',32767):1}
    ptr=np.array([0,n,n+2],'<i4')
    rows=np.array([*range(n),0,n-1],'<u2')
    root=np.sqrt(np.arange(256,dtype='<f8'))
    w=np.linspace(-1,1,n*d).astype('<f8').reshape((n,d),order='F' if d==24 else 'C')
    w[0,1]=-0.
    return C.Prior(keys,np.array([.375,1.25],'<f8'),np.ones(n,'<f8'),root,
      rows,np.full(n+2,255,np.uint8),ptr,w,np.arange(d,dtype='<f8'))

class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair=(build(4),build(24))
        cls.blob=C.encode(cls.pair)
    def verify(self,pair):
        b=C.encode(pair)
        q=C.decode(b,sha(b))
        self.assertEqual(C.encode(q),b)
        for x,y in zip(pair,q,strict=True):
            self.assertEqual(list(x.lookup.items()),list(y.lookup.items()))
            for k in ('idf','inv','root','rows','tf','ptr','w','b'):
                a,b=getattr(x,k),getattr(y,k)
                self.assertEqual((a.dtype,a.shape,a.tobytes()),(b.dtype,b.shape,b.tobytes()))
            self.assertEqual(x.w.flags.f_contiguous,y.w.flags.f_contiguous)
    def test_pair(self):self.verify(self.pair)
    def test_one_term(self):
        def one(p):
            return replace(p,lookup={next(iter(p.lookup)):0},idf=p.idf[:1],rows=p.rows[:-2],ptr=p.ptr[:2],tf=p.tf[:-2])
        self.verify(tuple(map(one,self.pair)))
    def test_integrity(self):
        b=self.blob
        self.assertRaises(ValueError,C.decode,b,'0'*64)
        self.assertRaises(ValueError,C.decode,bytearray(b),sha(b))
    def test_single_stream(self):
        b=self.blob
        for x in (b[:-6],b+b,b+b'XYZ',b+b'\0'*4,lzma.compress(lzma.decompress(b)+b'Z')):
            self.assertRaises(ValueError,C.decode,x,sha(x))
    def test_header(self):
        z=lzma.decompress(self.blob)
        for i,x in ((0,b'BADMAGIC'),(1,0),(2,1<<20),(3,4097),(4,1<<24),(5,1<<24),(6,2)):
            u=list(C.HEAD.unpack_from(z));u[i]=x
            b=lzma.compress(C.HEAD.pack(*u)+z[C.HEAD.size:])
            self.assertRaises(ValueError,C.decode,b,sha(b))
    def test_key_contract(self):
        p,r=self.pair
        for token in (True,b'x',1.0,32768,-32769,'β'*2049):
            keys={('a','b',token):0,('a','b','C'):1}
            self.assertRaises(ValueError,C.encode,(replace(p,lookup=keys),r))
    def test_arrays(self):
        p,r=self.pair
        for q in (replace(p,ptr=p.ptr.astype('<i8')),replace(p,rows=p.rows[::-1]),
          replace(p,tf=p.tf*0),replace(p,b=p.b[:1]),replace(p,idf=p.idf*np.nan)):
            self.assertRaises(ValueError,C.encode,(q,r))
        self.assertRaises(ValueError,C.encode,(r,p))

if __name__=='__main__':unittest.main()

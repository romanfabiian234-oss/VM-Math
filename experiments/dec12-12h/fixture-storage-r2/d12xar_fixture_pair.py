"""Bounded lossless fixture format for two private compact kernel priors.

Trusted in-memory data only. No file names, pickle, arbitrary array headers,
vocabulary files or environment hooks. Do not publish encoded priors.
"""
import hashlib,lzma,struct
from dataclasses import dataclass
import numpy as np

MAGIC=b'VMPAIR01'
HEAD=struct.Struct('<8sHIHIIBHIIB')
MAX_PACKED=4<<20
MAX_RAW=8<<20
MAX_MEMORY=64<<20
MAX_TOKENS=32768
MAX_DICT=512<<10
MAX_TERMS=65535
MAX_ROWS=4096
MAX_NNZ=750000
PAD=65535
def check(c,label):
    if not c:raise ValueError(label)
@dataclass(frozen=True)
class Prior:
    lookup:dict
    idf:np.ndarray
    inv:np.ndarray
    root:np.ndarray
    rows:np.ndarray
    tf:np.ndarray
    ptr:np.ndarray
    w:np.ndarray
    b:np.ndarray

    @property
    def n(self):return len(self.inv)

def _limits(n,t,r,f):
    check(1<=n<=MAX_ROWS and 1<=t<=MAX_TERMS and 2*t<=r<=MAX_NNZ and f in (0,1),'dimensions')

def _size(n,t,r,f,d):
    _limits(n,t,r,f)
    return 8*t+2*t+2*r+r+8*t+8*n+2048+8*n*d+8*d

def _validate(p,d,*,constructed=False):
    n,t,r=p.n,len(p.lookup),len(p.rows)
    _limits(n,t,r,0)
    check(type(p.lookup)is dict,'lookup')
    for a,dt,shape in ((p.idf,'<f8',(t,)),(p.inv,'<f8',(n,)),(p.root,'<f8',(256,)),
          (p.rows,'<u2',(r,)),(p.tf,'u1',(r,)),(p.ptr,'<i4',(t+1,)),(p.w,'<f8',(n,d)),(p.b,'<f8',(d,))):
        check(type(a)is np.ndarray and a.dtype==np.dtype(dt) and a.shape==shape,'shape/dtype')
        if a.dtype.kind=='f':check(np.isfinite(a).all(),'nonfinite')
    check(p.w.flags.c_contiguous or p.w.flags.f_contiguous,'weight layout')
    check(p.ptr[0]==0 and p.ptr[-1]==r and p.tf.min()>0 and p.rows.max()<n,'posting range')
    widths=np.diff(p.ptr.astype(np.int64))
    check(widths.min()>=2 and widths.max()<=n,'term frequencies')
    bad=p.rows[1:]<=p.rows[:-1]
    bad[p.ptr[1:-1]-1]=False
    check(not bad.any(),'row order')
    # decode creates all lookup keys/IDs itself from typed tokens and
    # contiguous enumeration, checking all references and uniqueness.
    if constructed:return
    for j,(key,i)in enumerate(p.lookup.items()):
        check(type(i)is int and i==j and type(key)is tuple and len(key)in(3,4),'term')
        check(all(type(v)in (str,int)for v in key),'token')
    return n,t,r,int(not p.w.flags.c_contiguous)

def _dictionary(values):
    encoded=bytearray()
    for x in values:
        if type(x)is int:
            check(-32768<=x<=32767,'signed tag')
            raw=struct.pack('<Hh',PAD,x)
        else:
            check(len(x)<=4096,'token length')
            b=x.encode('utf8');check(len(b)<=4096,'UTF8 length')
            raw=struct.pack('<H',len(b))+b
        check(len(encoded)+len(raw)<=MAX_DICT,'vocabulary length')
        encoded.extend(raw)
    return encoded

def _planes(x):
    return np.ascontiguousarray(x,dtype='<u2').view('u1').reshape(-1,2).T.tobytes()

def encode(pair):
    """Trusted prior objects only; no learned parameters are modified."""
    check(type(pair)is tuple and len(pair)==2,'prior pair')
    dims=tuple(_validate(p,d)for p,d in zip(pair,(4,24)))
    tokens=set()
    for p in pair:
        for key in p.lookup:
            tokens.update(key);check(len(tokens)<=MAX_TOKENS,'dictionary size')
    names=sorted(tokens,key=lambda v:(type(v).__name__,v))
    ids={tok:j for j,tok in enumerate(names)}
    words=_dictionary(names)
    total=HEAD.size+len(words)+sum(_size(*z,d)for z,d in zip(dims,(4,24)))
    check(total<=MAX_RAW,'raw length')
    s=bytearray(HEAD.pack(MAGIC,len(names),len(words),*dims[0],*dims[1]))
    s.extend(words)
    for p,(n,t,r,f)in zip(pair,dims):
        keys=np.full((4,t),PAD,dtype='<u2')
        for j,row in enumerate(p.lookup):keys[:len(row),j]=[ids[k]for k in row]
        delta=p.rows.astype(np.int32);delta[1:]-=p.rows[:-1]
        delta[p.ptr[:-1]]=p.rows[p.ptr[:-1]]
        s.extend(_planes(keys));s.extend(_planes(np.diff(p.ptr)));s.extend(_planes(delta))
        for a in (p.tf,p.idf,p.inv,p.root,p.w,p.b):s.extend(a.tobytes(order='A'))
    check(len(s)==total,'format size')
    out=lzma.compress(bytes(s),format=lzma.FORMAT_XZ,preset=6)
    check(len(out)<=MAX_PACKED,'packed length')
    return out

def _read(raw):
    check(HEAD.size<=len(raw)<=MAX_RAW,'raw length')
    magic,nt,sz,*v=HEAD.unpack_from(raw)
    check(magic==MAGIC and 0<nt<=MAX_TOKENS and 0<sz<=MAX_DICT,'header')
    shapes=(tuple(v[:4]),tuple(v[4:]))
    needed=HEAD.size+sz+sum(_size(*z,d)for z,d in zip(shapes,(4,24)))
    check(len(raw)==needed,'payload length')
    pos=HEAD.size;last=pos+sz;words=[]
    for _ in range(nt):
        check(pos+2<=last,'token length')
        n=struct.unpack_from('<H',raw,pos)[0];pos+=2
        if n==PAD:
            check(pos+2<=last,'tag')
            words.append(struct.unpack_from('<h',raw,pos)[0]);pos+=2
        else:
            check(n<=4096 and pos+n<=last,'token extent')
            words.append(raw[pos:pos+n].decode('utf8'));pos+=n
    check(pos==last and len(set(words))==nt,'token uniqueness')
    def take(dtype,n):
        nonlocal pos
        a=np.frombuffer(raw,dtype=dtype,count=n,offset=pos).copy()
        pos+=a.nbytes
        return a
    def unpack(n):
        data=take('u1',2*n).reshape(2,n)
        return np.ascontiguousarray(data.T).view('<u2').reshape(-1)
    out=[]
    for (n,t,r,f),d in zip(shapes,(4,24)):
        a,b,c,e=unpack(4*t).reshape(4,t)
        check(max(a.max(),b.max(),c.max())<nt and ((e==PAD)|(e<nt)).all(),'key reference')
        keys=[(words[i],words[j],words[k])if l==PAD else(words[i],words[j],words[k],words[l])
              for i,j,k,l in zip(a.tolist(),b.tolist(),c.tolist(),e.tolist())]
        lookup=dict(zip(keys,range(t)));check(len(lookup)==t,'duplicate key')
        width=unpack(t)
        check(width.min()>=2 and width.max()<=n and int(width.sum(dtype=np.int64))==r,'posting counts')
        ptr=np.r_[0,width.cumsum(dtype=np.int32)].astype('<i4')
        gaps=unpack(r).cumsum(dtype=np.int64)
        before=np.r_[0,gaps[ptr[1:-1]-1]]
        indexes=gaps-np.repeat(before,width)
        check(indexes.max()<n and indexes.min()>=0,'support range')
        rows=indexes.astype('<u2')
        tf=take('u1',r);idf=take('<f8',t);inv=take('<f8',n);root=take('<f8',256)
        w=take('<f8',n*d).reshape((n,d),order='F'if f else'C')
        p=Prior(lookup,idf,inv,root,rows,tf,ptr,w,take('<f8',d))
        _validate(p,d,constructed=True)
        out.append(p)
    check(pos==len(raw),'trailing data')
    return tuple(out)

def decode(blob,expected_sha256):
    """Local fixture integrity only; the expected digest must be independently trusted."""
    check(type(blob)is bytes and 0<len(blob)<=MAX_PACKED,'packed input')
    check(type(expected_sha256)is str and hashlib.sha256(blob).hexdigest()==expected_sha256,'digest')
    try:
        z=lzma.LZMADecompressor(format=lzma.FORMAT_XZ,memlimit=MAX_MEMORY)
        raw=z.decompress(blob,max_length=MAX_RAW+1)
        check(len(raw)<=MAX_RAW and z.eof and not z.unused_data,'single complete bounded XZ stream')
        return _read(raw)
    except (lzma.LZMAError,UnicodeError)as ex:raise ValueError('invalid fixture')from ex


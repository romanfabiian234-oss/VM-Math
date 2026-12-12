"""Rebuild a standalone VM-Math geometry baseline from pinned official GSM8K train."""
from pathlib import Path
import hashlib,argparse,json
import torch
from d12a_role_geometry import fit
from d12a_broad_package import prepare
from d12a_tiny_cpu import encode,Tiny

def build(train,precision='float32'):
    T,_=prepare(train)
    params=fit(T,'bound')
    blob=encode([x.tolist() for x in params],precision)
    digest=hashlib.sha256(blob).hexdigest();Tiny(blob,digest)
    return blob,digest

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--precision',choices=['float32','float64'],default='float32')
    args=parser.parse_args()
    if args.archive.exists():raise FileExistsError('choose a new path')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    payload,sig=build(args.train,args.precision)
    with args.archive.open('xb') as f:f.write(payload)
    print(json.dumps(dict(sha256=sig,bytes=len(payload),precision=args.precision)))

"""Evidence-only diagnostic for scope improvements and false rejections."""
import argparse
from pathlib import Path
from experiment_queue import atomic,read

def main(a):
    x=read(a.input); pairs={}
    for key, sl in x['results'].items():
        pairs[key]={k:{'incorrect':v['count']-v['answer'],'missing':v['refused']}
                     for k,v in sl.items()}
    atomic(a.out,dict(errors=pairs,scope='same frozen panel, no new rows or classifier changes'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);main(p.parse_args())

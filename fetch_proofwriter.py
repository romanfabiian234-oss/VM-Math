"""Download just two official ProofWriter test members via checked Range requests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

SOURCE='https://aristo-data-public.s3-us-west-2.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip'
SIZE=214185889
ETAG='"abe79e94eb3205ff0978c88eeffaeedc-26"'
FILES={'depth3':'proofwriter-dataset-V2020.12.3/OWA/depth-3/meta-test.jsonl',
       'natlang':'proofwriter-dataset-V2020.12.3/OWA/NatLang/meta-test.jsonl'}


def fetch(start,end,directory):
    headers=directory/'range.headers'
    body=directory/'range.bin'
    length=end-start+1
    if not 0<length<=3_000_000:
        raise ValueError('bounded member range exceeded')
    cmd=('curl','-fsS','--range',f'{start}-{end}','--max-filesize',str(length),
         '--connect-timeout','8','--max-time','25','--dump-header',str(headers),
         '--output',str(body),SOURCE)
    subprocess.run(cmd,check=True,timeout=30)
    data=body.read_bytes()
    h=headers.read_text()
    if (len(data)!=length or not re.search(rf'(?im)^content-range:\s*bytes {start}-{end}/{SIZE}\s*$',h)
        or not re.search(rf'(?im)^etag:\s*{re.escape(ETAG)}\s*$',h)):
        raise ValueError('server did not return immutable expected byte range')
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    result={}
    with tempfile.TemporaryDirectory() as t:
        path=Path(t)
        local=path/'sparse.zip'
        start=SIZE-65536
        with local.open('wb') as f:
            f.seek(start)
            f.write(fetch(start,SIZE-1,path))
        with zipfile.ZipFile(local) as z:
            metadata={key:z.getinfo(name) for key,name in FILES.items()}
        for key,member in metadata.items():
            start=member.header_offset
            end=start+member.compress_size+2048
            fragment=fetch(start,end,path)
            if fragment[:4]!=b'PK\x03\x04':
                raise ValueError('missing local member header')
            with local.open('r+b') as f:
                f.seek(start)
                f.write(fragment)
        with zipfile.ZipFile(local) as z:
            for key,member in metadata.items():
                if member.file_size>25_000_000:
                    raise ValueError('uncompressed member too large')
                total,n=0,0
                hash_=sha256()
                try:
                    with z.open(member) as original,(a.out/f'{key}.jsonl').open('xb') as copied:
                        for row in original:
                            total+=len(row)
                            if total>member.file_size:
                                raise ValueError('member size mismatch')
                            copied.write(row)
                            hash_.update(row)
                            n+=1
                except BaseException:
                    # Remove only an output this run created; preserve an existing file.
                    if total:
                        (a.out/f'{key}.jsonl').unlink(missing_ok=True)
                    raise
                if total!=member.file_size:
                    raise ValueError('member output truncated')
                result[key]=dict(member=member.filename,steps_read=n,bytes=total,
                                 sha256=hash_.hexdigest(),crc32=member.CRC)
    print(json.dumps(dict(source=SOURCE,etag=ETAG,files=result),indent=2))


if __name__=='__main__':
    main()

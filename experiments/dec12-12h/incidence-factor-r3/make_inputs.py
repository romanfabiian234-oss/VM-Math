import argparse,hashlib,json,pathlib,struct
def records():
 profiles=[('flat',[1]*6,[[1,2,1,1]for _ in range(6)]),('two_value',[1,2,1,2,1,2],[[1,0,1,2],[2,1,1,1]]*3),('distinct_chain',[1,2,3,4,5,6],[[a,0,1,a+1]for a in range(1,7)])]
 for name,x,s in profiles:
  vals=x+[r[3]for r in s[:-1]]
  for B in(1,32,256):
   shape=[B,12,11];z=b''.join(struct.pack('<d',((b*13+t*7+j*5)%17-8)/4)for b in range(B)for t in range(12)for j in range(11));ok=bytes(int(j<6+t//2 and vals[j]==s[t//2][0 if t%2==0 else 2])for b in range(B)for t in range(12)for j in range(11));yield json.dumps([name,B,6,6,x,s,shape,z.hex(),shape,ok.hex()],separators=(',',':')).encode('ascii')+b'\n'

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();raw=b''.join(records());h=hashlib.sha256(raw).hexdigest();assert h=='bbd0fbae8c765d74d872b87bc41748686a4be76548a3035f9ca0fd991e785d1d';assert len(raw)==2061117
 with a.out.open('xb')as f:f.write(raw)
 print(json.dumps({'bytes':len(raw),'sha256':h}))

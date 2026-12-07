"""Run the checked sample inputs through VM-Math exact in real subprocesses."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parent
    values=json.loads((root/'examples'/'exact-cases.json').read_text())
    out=[]
    for row in values:
        p=subprocess.run([sys.executable,str(root/'vm_math_exact.py'),'--domain',row['domain']],
                         input=row['input'],encoding='utf-8',capture_output=True,timeout=15)
        try:
            got=json.loads(p.stdout)
        except ValueError:
            got={}
        expected=row['expect']
        ok=(all(got.get(k)==v for k,v in expected.items()) and
            p.returncode==int(expected['status']=='unsupported'))
        out.append(dict(name=row['name'],domain=row['domain'],checked=ok,result=got))
    print(json.dumps(dict(passed=sum(x['checked'] for x in out),cases=out),ensure_ascii=False,indent=2))
    return int(not all(x['checked'] for x in out))


if __name__=='__main__':
    raise SystemExit(main())

"""Static source qualification only: no Lean code, tactics, imports or build executed."""
import argparse, re, tarfile
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
PIN={
 'mil.tar.gz':'cebc52d2156a6f8b019cb76dbb3bf9db6a9fd6a74ecf43e5a7160f40e3d415e9',
 'fm.tar.gz':'09665509a75e0e00b85dc385935306844ca551b075a89287c33ec92a8e7dc802',
}
MIL=re.compile(r'MIL/(C\d{2}_[^/]+)/(?:(solutions)/Solutions_)?(S\d{2}_[^/]+\.lean)$')
FM=re.compile(r'FormalisingMathematics2024/(?:(Solutions)/)?(Section\d\d[^/]+)/([^/]+\.lean)$')
BOUND=re.compile(r'(?m)^(?:(?:private|protected|public|noncomputable|local) +)*(example|theorem|lemma|def|abbrev|instance|section|namespace|end|variable|notation|open|attribute|include|omit)\b')
PROOF=re.compile(r':=\s*by\b')
PLACE=re.compile(r'\b(?:sorry|admit|sorryAx)\b')
TACTIC=re.compile(r'(?m)^\s*(?:[·•] *)?(?:rw|nth_rw|simp|simpa|have|suffices|calc|exact|refine|apply|intro|constructor|rcases|obtain|rwa|linarith|nlinarith|ring|ring_nf|norm_num|omega|use|left|right|assumption|contradiction)\b')
def strip(s):
    i=0;depth=0;out=[]
    while i<len(s):
        y=s[i:i+2];c=s[i]
        if y=='/-':depth+=1;out.extend('  ');i+=2
        elif depth and y=='-/':depth-=1;out.extend('  ');i+=2
        elif not depth and y=='--':
            j=s.find('\n',i)
            if j==-1:break
            out.extend(' '*(j-i));i=j
        elif not depth and c=='"':
            j=i+1
            while j<len(s) and s[j]!='"':
                j+=2 if s[j]=='\\' else 1
            j=min(j+1,len(s));out.extend('\n' if x=='\n' else ' ' for x in s[i:j]);i=j
        else:out.append(' ' if depth and c!='\n' else c);i+=1
    if depth:raise ValueError('unterminated comment')
    return ''.join(out)
def shape(s):
    return tuple(re.findall(r"[\w'₀-₉]+|:=|\S",s))
def chunks(s,*,full=False):
    s=strip(s); blocks=list(BOUND.finditer(s))
    for i,m in enumerate(blocks):
        kind=m[1]
        if kind not in ('example','theorem','lemma'):continue
        tail=s[m.end():blocks[i+1].start() if i+1<len(blocks) else len(s)]
        q=PROOF.search(tail)
        if not q:continue
        sig=tail[:q.start()].strip(); proof=tail[q.end():]
        name=''
        if kind!='example':
            a=re.match(r"([\w.'₀-₉]+)\b",sig)
            if not a:continue
            name=a[1];sig=sig[a.end():].strip()
        k=shape(sig)
        if len(k)<4 or len(k)>300:continue
        # Count recognizable authored tactic lines; neither a semicolon count nor kernel states.
        row=name,k,bool(PLACE.search(proof)),len(TACTIC.findall(proof)),bool(re.search(r'\brw\s*\[',proof))
        yield (*row,proof) if full else row
def read_sheets(p,*,full=False):
    assert digest(p)==PIN[p.name]
    sheets=defaultdict(dict)
    with tarfile.open(p,'r|gz') as z:
        for m in z:
            if not m.isfile() or '/' not in m.name:continue
            tail=m.name.split('/',1)[1]
            if p.name=='mil.tar.gz':
                a=MIL.fullmatch(tail)
                if not a:continue
                group,sol,file=a.groups()
            else:
                a=FM.fullmatch(tail)
                if not a:continue
                sol,group,file=a.groups()
            if not 0<m.size<=200000:raise ValueError('size')
            k=(group,file);side=bool(sol)
            if side in sheets[k]:raise ValueError('duplicate')
            sheets[k][side]=list(chunks(z.extractfile(m).read().decode('utf-8'),full=full))
    return sheets
def run_one(p):
    sheets=read_sheets(p)
    all_keys=set(); paired=defaultdict(set); rewrite=defaultdict(set); c=Counter()
    for (g,f),side in sheets.items():
        for rows in side.values():all_keys.update(x[1] for x in rows)
        if set(side)!={True,False}:continue
        c['paired files']+=1
        exercises={(n,k) for n,k,p,_,_ in side[False] if p}
        c['unique placeholder signatures per sheet']+=len(exercises)
        solutions=defaultdict(list)
        for n,k,p,steps,rw in side[True]:
            if not p:solutions[n,k].append((steps,rw))
        for n,x in exercises:
            hits=solutions.get((n,x),())
            if not hits:continue
            c['matching placeholder + solution']+=1
            if max(z[0] for z in hits)<2:continue
            paired[x].add(g)
            if any(steps>=2 and rw for steps,rw in hits):rewrite[x].add(g)
    return c,all_keys,paired,rewrite
def aggregate(root):
    a,b=[run_one(root/f) for f in PIN]
    def digest_rows(v):
        return sha256(repr(sorted(v)).encode()).hexdigest()
    def describe(x,other):
        c,all_keys,paired,rw=x
        kept=set(paired)-other[1]
        return {'totals':dict(c),'all_signatures':len(all_keys),'multi_step':len(paired),
          'multi_step_cross_source_dedup':len(kept),'multi_step_rewrite_subset':len(kept&set(rw)),
          'groups_after_dedup':len({g for k in kept for g in paired[k]}),'statement_seal':digest_rows(kept)}
    return dict(mil=describe(a,b),imperial=describe(b,a),exact_all_signature_overlap=len(a[1]&b[1]),
         input_sha256=PIN,fit_admitted=False,kernel_executed=False,
         scope='shallow token match and written tactic lines; headers may depend on local variables; no validated tactic states')
def check():
    assert list(chunks('example (p : Prop) : p → p := by\n  /- /- sorry -/ -/\n  intro h\n  exact h\n'))[0][2:]==(False,2,False)
    assert list(chunks('theorem A (p : Prop) : p → p := by\n  sorry\n'))[0][2]
    assert list(chunks('example : (1 : Nat) = 1 := by\n  -- admit\n  rw [foo]\n  exact rfl'))[0][2:]==(False,2,True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();check();atomic(a.out,aggregate(a.source))

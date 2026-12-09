"""Static author competition source qualification; no execution of Lean source."""
import argparse, re,tarfile
from collections import Counter,defaultdict
from pathlib import Path
from audit_formalgeo_proof_source_v266 import digest
from audit_authored_lean_pair_v279 import strip
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic
PIN='706ad3c134f83fc9079f61ba6e29cb94e92ccc43e43f0a8b78386c3d940c6532'
PREFIX='compfiles-03f9525a489c95e730bbe22a85f0ae08bc595fc0/Compfiles/'
ATTR=re.compile(r'\b(?:GPT(?:-[\w.]+)?|ChatGPT|Claude|Gemini|DeepSeek|Kimi|Codex|Copilot|o[134]-mini|Qwen)\b',re.I)
CHUNK=re.compile(r'(?m)^\s*(problem|determine|end|namespace|snip)\b')
TACTIC=re.compile(r'(?m)^\s*(?:[·•]\s*)?(?:calc|have|suffices|refine|exact|apply|nlinarith|linarith|ring|ring_nf|positivity|norm_num|rw|simp|simpa|omega|constructor|rcases|obtain|by_cases|intro)\b')
TAG=re.compile(r'(?m)^[ \t]*problem_file[ \t]*\{[^\n}]*tags[ \t]*:=[ \t]*\[([^\]]*)\]')
NAME=re.compile(r"\s*([\w.']+)\b")
SKIP=re.compile(r'\bsorry\b|\badmit\b|\bsorryAx\b')
def rows(p):
    if digest(p)!=PIN:raise ValueError('author archive')
    with tarfile.open(p,'r|gz') as tar:
        for m in tar:
            if not m.name.startswith(PREFIX):continue
            path=m.name[len(PREFIX):]
            if not m.isfile() or not re.fullmatch(r"[A-Za-z0-9_'.-]+\.lean",path):continue
            if not 0<m.size<320000:raise ValueError('candidate file cap')
            code=tar.extractfile(m).read().decode()
            title=path.removesuffix('.lean')
            src=re.match('[A-Za-z_]+',title)
            if not src:continue
            family=src[0].casefold()
            source_header=code.split('-/',1)[0] if code.lstrip().startswith('/-') else ''
            try:t=strip(code)
            except ValueError:continue
            tags=TAG.search(t)
            topic=set(re.findall(r'\.(\w+)',tags[1])) if tags else set()
            parts=list(CHUNK.finditer(t))
            for i,a in enumerate(parts):
                if a[1]!='problem':continue
                b=parts[i+1].start() if i+1<len(parts) else len(t)
                s=t[a.end():b]; n=NAME.match(s)
                if not n or ':=' not in s:continue
                sig,proof=s[n.end():].split(':=',1)
                yield title,family,topic,sig.strip(),proof,bool(ATTR.search(source_header))
def norm(s):
    t=re.findall(r"[^\W\d]\w*|\d+|\S",s)
    m={}
    return tuple(m.setdefault(x,'$'+str(len(m))) if len(x)==1 and x.isascii() and x.isalpha() else x for x in t)
def audit(p):
    ct=Counter();teams=defaultdict(Counter);seals=defaultdict(set)
    for n,f,t,s,proof,attr in rows(p):
        ct['problem declarations parsed']+=1
        if not t&{'Inequality','Algebra'}:continue
        ct['tagged algebra or inequality']+=1
        if f=='imo':ct['excluded IMO']+=1;continue
        if attr:ct['excluded explicit assistant attribution']+=1;continue
        c=teams[f];c['eligible']+=1
        if SKIP.search(proof):c['placeholder proof']+=1;continue
        c['no visible placeholder']+=1
        if len(TACTIC.findall(proof))>=2:
            c['two or more written tactic lines']+=1
            seals[f].add(H(norm(s)))
    return dict(scope='static qualification only; no author code executed, no claims of compiled or independent proof accuracy',
     counts=dict(ct),contests={f:dict(a) for f,a in teams.items()},different_contest_scoped_proof_signatures={f:len(s) for f,s in seals.items()},
     normalized_shared_across_contests=sum(a for a in Counter(x for s in seals.values() for x in s).values() if a>1),
     source_sha256=PIN,fit_admitted=False)
def check():
    assert norm('(A : ℝ) : A ≤ A')==norm('(B : ℝ) : B ≤ B')
    assert not SKIP.search(strip('/- sorry -/\n exact h'))
    assert ATTR.search('Authors: Foo, Kimi K3')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))

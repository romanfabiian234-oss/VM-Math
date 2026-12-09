"""Original ChartQA-H validation: qualify uniquely recoverable ordered differences."""
import argparse,csv,io,json,re,zipfile
from collections import Counter
from hashlib import sha256
from pathlib import Path

from audit_tabmwp_goal_scope_v182 import number,norm,source_split,table
from experiment_queue import atomic

COMMIT='af8b6f5c08c95085271561c2a3f9d15f2b5a9031'
ARCHIVE_HASH='1bf310e5a51101681495c4a24f4f29d22c4f70b52df24e2e4feb0d79cae3c160'
ARCHIVE_LENGTH=875370872
RANGES=((866999989,292276,'9df1cbfbe9456dd208ecc12a4429f5259c59dad9df0d882d14c2a2db705bece7'),
       (867292265,8078607,'35706b88c7eb6277332e75338e8d6e99b47ae7707b0a6cbada18f632db5f94f9'))
BASE='ChartQA Dataset/val/'
FORM=re.compile(r'^how (?:many|much) (more|fewer|less)\b')
THAN=re.compile(r'\b(?:than|then)\b')
BAD_CONTEXT=re.compile(r'\b(?:sum|average|combined|ratio|percent|twice|total of)\b')
MIN=24;REVERSED=5

def file_digest(fp, start, length):
    fp.seek(start);return sha256(fp.read(length)).hexdigest()
def contains(text,label):
    return bool(re.search(r'(?<!\w)'+re.escape(label)+r'(?!\w)',text))
def check(z, row, leave, known):
    q=norm(row['query']); gold=number(str(row['label']))
    m=FORM.match(q)
    sep=list(THAN.finditer(q))
    if not m or len(sep)!=1 or sep[0].start()<=m.end() or BAD_CONTEXT.search(q):
        return 'no_single_explicit_direction',None
    if gold is None or gold.denominator!=1 or gold<=0:return 'nonpositive_or_nonnumeric_answer',None
    if q in known:return 'training_question_overlap',None
    raw_name=row['imgname']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+\.png',raw_name):return 'unsafe_or_unknown_chart_name',None
    f=BASE+'tables/'+raw_name[:-4]+'.csv'
    try:
        i=z.getinfo(f)
        if not 0<i.file_size<=100000:return 'outside_csv_size',None
        rr=list(csv.reader(io.StringIO(z.read(f).decode('utf-8-sig'))))
    except (UnicodeDecodeError,KeyError,ValueError,csv.Error,zipfile.BadZipFile):return 'table_unavailable',None
    if not 4<=len(rr)<=31 or any(len(r)!=2 for r in rr):return 'outside_single_series_scope',None
    tt=tuple(tuple(norm(s) for s in r) for r in rr)
    if tt in leave:return 'training_table_overlap',None
    vals=[]
    for n,(label,v) in enumerate(tt[1:],1):
        a=number(v)
        if len(label)<2 or a is None or a.denominator!=1 or not 0<=a<=20000:return 'unsupported_label_or_value',None
        vals.append((n,label,a))
    if len({a[1] for a in vals})!=len(vals):return 'nonunique_label',None
    a,b=sep[0].span()
    left=[s for s in vals if contains(q[m.end():a],s[1])]
    right=[s for s in vals if contains(q[b:],s[1])]
    if len(left)!=1 or len(right)!=1 or left[0]==right[0]:return 'entity_alignment_not_unique',None
    l,r=left[0],right[0]
    if m[1]!='more':l,r=r,l
    if l[2]-r[2]!=gold:return 'direction_and_gold_disagree',None
    return None,(tt,raw_name,l[0],r[0],m[1])

def main(a):
    if a.source.stat().st_size!=ARCHIVE_LENGTH:raise ValueError('wrong source length')
    with a.source.open('rb') as fp:
        if any(file_digest(fp,x,y)!=h for x,y,h in RANGES):raise ValueError('source range digest mismatch')
    tab=source_split(a.training_source,'train')
    leave={table(r['table']) for r in tab.values()};known={norm(r['question']) for r in tab.values()}
    bad=Counter();out={};kinds=Counter()
    with zipfile.ZipFile(a.source) as z:
        rows=json.loads(z.read(BASE+'val_human.json'))
        if len(rows)!=960:raise ValueError('author record count mismatch')
        for r in rows:
            why,item=check(z,r,leave,known)
            if item is None:bad[why]+=1;continue
            tt,name,l,k,kind=item
            if tt in out:bad['same_table']+=1;continue
            out[tt]=(name,l,k,kind);kinds[kind]+=1
    assert sum(bad.values())+len(out)==len(rows)
    atomic(a.out,dict(rows=len(rows),eligible=len(out),direction_counts=kinds,rejected=bad,
                      admitted=len(out)>=MIN and kinds['fewer']+kinds['less']>=REVERSED,
                      minimum=MIN,minimum_less_family=REVERSED,source_commit=COMMIT,
                      advertised_archive_sha256=ARCHIVE_HASH,verified_ranges=RANGES,
                      seal=sha256(json.dumps(sorted(out.values())).encode()).hexdigest(),
                      scope='Human ChartQA queries and supplied chart tables. Explicit grammar and original numerical answer verified, but not author-provided program labels. No training or scoring.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--training-source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);main(p.parse_args())

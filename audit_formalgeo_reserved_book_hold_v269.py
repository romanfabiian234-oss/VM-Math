"""Measure fit on a quarantined proof cohort without reading model outputs."""
import argparse,json,re
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from audit_formalgeo_proof_source_v266 import records,source,digest,BASE
from audit_formalgeo_matched_schedule_v268 import match,identity
from audit_geometry_requested_target_v264 import PIN as GEO_PIN
from audit_geometry_source_root_v265 import textbook_chapter
from experiment_queue import atomic
def original_chapters(p):
    assert digest(p)==GEO_PIN['train.zip']
    out={}
    with ZipFile(p) as z:
        for m in z.namelist():
            if re.fullmatch(r'train/\d+/data\.json',m):
                r=json.loads(z.read(m));book=textbook_chapter(r['source']);assert book is not None
                out[r['id']]=book
    assert len(out)==2101
    return out
def run(source_dir,ge3):
    chapter=original_chapters(ge3)
    available={}; seen={}; coverage=Counter()
    for r in records(source_dir/'formalgeo7k_v1.tar.gz'):
        s=source(r)
        if s not in ('GeoQA','GeoQA-angle','ge3-train','ge3-validation'):continue
        d=identity(r)
        # Diagram image representations differ; this dedup excludes exact formal statement only.
        seen.setdefault(s,set()).add(d)
        if s not in ('GeoQA','ge3-train'):continue
        coverage[s+'_raw']+=1
        try: pairs=match(r)
        except ValueError:continue
        k=chapter.get(int(BASE.fullmatch(r['source'])[1])) if s=='ge3-train' else None
        available.setdefault(s,{})[d]=(r['problem_id'], k, pairs)
    fits=available.get('GeoQA',{})
    other=seen['GeoQA']|seen['GeoQA-angle']|seen['ge3-validation']
    candidate={k:v for k,v in available.get('ge3-train',{}).items() if v[1] and k not in other}
    by=defaultdict(list)
    for row in candidate.values():by[row[1].split('-')[0]].append(row)
    geo_seal=sha256(repr(sorted(candidate.values())).encode()).hexdigest()
    # Dedicated candidate pool only; lock exact rules, design and side assignment before evaluating a model.
    return dict(geoqa_fit_roots=len(fits),ge3_quarantined_roots=len(candidate),
        ge3_paired_contrasts=sum(len(k[2]) for k in candidate.values()),ge3_chapters=len({k[1] for k in candidate.values()}),
        ge3_book_root_counts={k:len(v) for k,v in by.items()}, ge3_seal=geo_seal,
        minimum_volume_only=len(fits)>=40 and len(candidate)>=25,fit_admitted=False,
        reserved_scope='author proof schedule given gold theorem candidates, not full proof or numeric solver')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','geom_train','out'):p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args()
    atomic(a.out,run(a.source,a.geom_train))

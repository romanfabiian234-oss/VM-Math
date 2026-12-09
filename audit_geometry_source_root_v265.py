"""Reconcile equivalent author chapter spellings without loosening numeric gates."""
import argparse,re
from pathlib import Path
from audit_geometry_requested_target_v264 import audit
from experiment_queue import atomic
FAMILY=re.compile(r'textbook\s*([1-9]\d*)[_\s-]*chapter[_\s-]*(\d+)\b',re.I)
def textbook_chapter(s):
    m=FAMILY.match(s.strip())
    if m:return f'book{int(m[1])}-chapter{int(m[2])}'
    return None
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args()
    assert textbook_chapter('Textbook 2_Chapter 11 - Areas of Polygons and Circles.pdf')=='book2-chapter11'
    assert textbook_chapter('textbook2_chapter11.pdf page 6')=='book2-chapter11'
    assert textbook_chapter('textbook1_chapter_8')=='book1-chapter8'
    atomic(a.out,audit(a.source,identify_chapter=textbook_chapter,expanded=True))

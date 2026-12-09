import json
from pathlib import Path
import subprocess
import sys

from experiment_queue import atomic, checksum, read
from research_frontier import admit


def recipe():
    return dict(id='follow',lane='natural',priority=10,after=['pilot'],
                checks=[dict(left=['pilot','score'],minimum=5)],
                accept_pass=True,hypothesis='replicate',jobs=[{'id':'repeat'}])


def test_negative_has_different_branch_and_corrupt_never_passes(tmp_path):
    p=tmp_path/'result.json'
    baseline={'pilot':{'status':'complete'}}
    jobs={'pilot':{'expected':str(p),'keys':['score']}}
    yes=recipe()
    no=dict(yes,id='diagnose',accept_pass=False)
    def selected():
        return [x['series'] for x in admit({'series':[yes,no]},[],baseline,jobs,read,checksum)]
    atomic(p,{'score':4})
    assert selected()==['diagnose']
    atomic(p,{'score':5})
    assert selected()==['follow']
    atomic(p,{'score':'5'})
    assert selected()==[]
    p.unlink()
    assert selected()==[]


def test_persisted_admission_recovers_without_old_catalog_or_duplicate(tmp_path):
    worker=tmp_path/'worker.py'
    worker.write_text("import sys,json\nopen(sys.argv[1],'w').write(json.dumps({'score':6}))\n")
    def job(i):
        return dict(id=i,script='worker.py',args=[i+'.json'],expected=i+'.json',keys=['score'],
                    max_threads=1,ram=128,seconds=1,timeout=20)
    atomic(tmp_path/'base.json',{'jobs':[job('pilot')]})
    r=dict(recipe(),jobs=[dict(job('repeat'),needs=['pilot'])])
    catalog=tmp_path/'frontier-def.json'
    atomic(catalog,{'series':[r]})
    entry=Path(__file__).resolve().parents[1]/'experiment_queue.py'
    cmd=[sys.executable,str(entry),'base.json','--frontier',catalog.name,'--state','queue',
         '--disk-reserve-mib','192','--start-window-s','30']
    def events():
        return [json.loads(line) for line in subprocess.check_output(cmd,cwd=tmp_path,text=True).splitlines()]
    first=events()
    assert [e['job'] for e in first if e['event']=='start']==['pilot','repeat']
    assert len([e for e in first if e['event']=='series_admitted'])==1
    # Reproduce interruption between registry write and queue journal update:
    # recovery must keep the admitted job even if the catalog is later replaced.
    ledger=tmp_path/'queue'/'queue.json'
    saved=read(ledger);del saved['repeat'];atomic(ledger,saved)
    (tmp_path/'repeat.json').unlink()
    atomic(catalog,{'series':[]})
    assert [e['job'] for e in events() if e['event']=='start']==['repeat']
    assert not [e for e in events() if e['event'] in {'start','series_admitted'}]

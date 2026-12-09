from pathlib import Path
import json
import subprocess
import sys
import time
import pytest
from experiment_queue import atomic,read
from research_inbox import publish,packets

def test_ready_is_atomic_idempotent_and_immutable(tmp_path):
    inbox=tmp_path/'ready';inbox.mkdir()
    (inbox/'.draft-stale').write_text('partial{')
    assert packets(inbox)==[]
    source=tmp_path/'prepared'
    obj=dict(id='proposal',jobs=[{'id':'task'}],hypothesis='new scope')
    atomic(source,obj)
    target=publish(source,inbox); first=target.read_bytes()
    assert publish(source,inbox).read_bytes()==first
    atomic(source,dict(obj,hypothesis='changed'))
    with pytest.raises(ValueError,match='new ID'):
        publish(source,inbox)

def test_ready_is_seen_during_live_job_and_records_idle_after_drain(tmp_path):
    base=tmp_path/'base.json';state=tmp_path/'state'; inbox=tmp_path/'inbox'
    runner=Path(__file__).resolve().parents[1]/'experiment_queue.py'
    (tmp_path/'worker.py').write_text(
        "import json,sys,time\nfrom pathlib import Path\n"
        "if sys.argv[1]=='first.json':\n"
        "  end=time.monotonic()+12\n"
        "  while not Path('go').exists() and time.monotonic()<end: time.sleep(.025)\n"
        "  assert Path('go').exists()\n"
        "Path(sys.argv[1]).write_text(json.dumps({'ok':True}))\n")
    def job(key,needs=()):
        return dict(id=key,script='worker.py',args=[key+'.json'],expected=key+'.json',keys=['ok'],
                    needs=list(needs),max_threads=1,ram=64,seconds=1,timeout=20)
    atomic(base,{'jobs':[job('first')]})
    command=[sys.executable,str(runner),'base.json','--state','state','--inbox','inbox','--max-heavy','1']
    with (tmp_path/'logs').open('w') as logging:
        p=subprocess.Popen(command,cwd=tmp_path,stdout=logging)
        try:
            end=time.monotonic()+5
            while '"event": "start"' not in (tmp_path/'logs').read_text() and time.monotonic()<end:
                time.sleep(.025)
            assert '"event": "start"' in (tmp_path/'logs').read_text()
            proposal=tmp_path/'proposal'
            atomic(proposal,dict(id='new',hypothesis='next operation',jobs=[job('second',['first'])]))
            publish(proposal,inbox)
            (tmp_path/'go').touch()
            assert p.wait(timeout=6)==0
        finally:
            if p.poll() is None:p.kill();p.wait(timeout=2)
    events=[json.loads(x) for x in (tmp_path/'logs').read_text().splitlines()]
    starts=[x for x in events if x['event']=='start']
    assert [x['job'] for x in starts]==['first','second']
    assert 0<=starts[-1]['observed_idle_s']<2
    assert read(state/'last-idle.json')['reason']=='queue_drained'
    assert subprocess.run(command,cwd=tmp_path,check=True,capture_output=True).stdout.count(b'"event": "start"')==0

@pytest.mark.parametrize('args', [['--threads','1'],['--threads=1']])
def test_reject_dispatcher_owned_threads_before_durable_publication(tmp_path,args):
    inbox=tmp_path/'ready'
    src=tmp_path/'proposal'
    atomic(src,dict(id='bad',hypothesis='diagnostic',jobs=[dict(id='worker',args=args)]))
    with pytest.raises(ValueError, match='thread counts belong to the dispatcher'):
        publish(src,inbox)
    assert packets(inbox)==[]

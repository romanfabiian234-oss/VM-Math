from pathlib import Path
from experiment_queue import atomic,checksum,read
from research_frontier import admit

def test_receipts_and_failed_prerequisites_are_not_false_science(tmp_path):
    p=tmp_path/'checked.json'
    j={'source':{'keys':['score'],'expected':str(p)}}
    q={'source':{'status':'complete'}}
    recipe=dict(id='experiment',lane='quality',priority=1,after=['source'],
      checks=[dict(left=['source','score'],minimum=4)],accept_pass=True,
      hypothesis='compare',jobs=[{'id':'new'}])
    catalog={'series':[recipe]}; status={}
    assert not admit(catalog,[],q,j,read,checksum,dispositions=status)
    assert status=={'experiment':'receipt_unavailable'}
    atomic(p,{'score':1})
    assert not admit(catalog,[],q,j,read,checksum,dispositions=status)
    assert status=={'experiment':'threshold_not_met'}
    q['source']['status']='failed'
    assert not admit(catalog,[],q,j,read,checksum,dispositions=status)
    assert status=={'experiment':'prerequisite_terminal'}
    q['source']['status']='complete'
    atomic(p,{'score':5})
    assert admit(catalog,[],q,j,read,checksum,dispositions=status)
    assert status=={'experiment':'admitted_this_scan'}

def test_failure_fallback_can_use_good_checkpoint_but_not_failed_input(tmp_path):
    import pytest
    p=tmp_path/'valid.json'
    atomic(p,{'score':5})
    spec={k:{'keys':['score'],'expected':str(p)} for k in ('prior','bad')}
    state={'prior':{'status':'complete'},'bad':{'status':'failed','exit':1}}
    row=dict(id='diagnose',lane='quality',priority=1,after=['prior'],terminal_failure={'job':'bad','exit':1},
             checks=[dict(left=['prior','score'],minimum=4)],accept_pass=True,hypothesis='diagnose',
             jobs=[{'id':'new','needs':['prior']}])
    assert admit({'series':[row]},[],state,spec,read,checksum)[0]['evidence'][0]['kind']=='terminal_failure'
    state['bad']['exit']=-9
    assert not admit({'series':[row]},[],state,spec,read,checksum)
    state['bad']['exit']=1
    row['jobs'][0]['needs'].append('bad')
    with pytest.raises(ValueError,match='failed job'):
        admit({'series':[row]},[],state,spec,read,checksum)

def test_impossible_child_never_occupies_pending_budget(tmp_path):
    import json,subprocess,sys
    (tmp_path/'worker.py').write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "if sys.argv[1]=='fail': sys.exit(1)\n"
        "Path(sys.argv[1]+'.json').write_text(json.dumps({'score':5}))\n")
    def job(key,deps=()):
        return dict(id=key,script='worker.py',args=[key],expected=key+'.json',
                    keys=['score'],needs=list(deps),ram=64,max_threads=1,seconds=1,timeout=20)
    atomic(tmp_path/'m.json',{'jobs':[job('fail'),job('impossible',['fail'])]})
    atomic(tmp_path/'f.json',{'series':[dict(id='real-fallback',lane='unit',priority=1,
        hypothesis='use another valid input',after=[],terminal_failure={'job':'fail','exit':1},
        checks=[],accept_pass=True,jobs=[job('alternative')])]})
    script=Path(__file__).resolve().parents[1]/'experiment_queue.py'
    out=subprocess.check_output([sys.executable,str(script),'m.json','--frontier','f.json','--state','state'],
                                text=True,cwd=tmp_path)
    events=list(map(json.loads,out.splitlines()))
    assert any(x['event']=='skipped' and x['reason']=='upstream_failed' for x in events)
    assert read(tmp_path/'state'/'queue.json')['alternative']['status']=='complete'

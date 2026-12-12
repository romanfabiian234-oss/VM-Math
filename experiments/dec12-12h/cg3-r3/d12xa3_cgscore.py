"""CG3 scoring only: fixed nominal sample labels and exact finite partition expectations."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import argparse,json,math
import d12xa3_cgmodel as M
H=M.H;G=M.G;D=M.D
assert H(Path(M.__file__))=='9708a8dfa11ec3cc6131d118be7b8bad889f8f789573435dd8526198ab6426e8'
NPZ='16865d24e251e864f1bef4d7181eb643b14bb83fdfc5cd28659246315469cc39'
STATES='6d6c23079ae025ad958751736ad3f4d25782d649112bb7524c0234a0b331fec4'
def at(z,q):
    return np.take_along_axis(z,q[:,:,None],axis=2)[:,:,0]
def connected(q,n,m):
    return np.array([set(range(n,n+m-1))<=set(g)for g in q])
def evaluate(fr,g,teacher,predictions,seed,states):
    n,m=fr.n,fr.m
    raw=fr.logits(np.array(G.BETAS,dtype=float))
    if teacher=='interaction':
        raw+=2*fr.X[:,:,:,0]*fr.X[:,:,:,2]
    true_z=raw*math.log(2)
    true_ln,p=D.infer(true_z,fr.ok,n)
    best,oracle_map=D.decode(raw,fr.ok,n)
    d={}
    for arm in (*G.ARMS,'oracle'):
        if arm=='oracle':
            z,ln,mu,graph,role=true_z,true_ln,p,oracle_map,p.argmax(axis=2)
        else:
            name=f's{seed}_{teacher}_{arm}'
            key=f'{name}_{n}_{m}_'
            z,ln,mu,graph,role=(predictions[key+k] for k in ('z','ln','mu','map','role'))
            assert np.array_equal(z,fr.logits(np.array(states[name]['w'])))
            assert np.array_equal(mu.argmax(2),role)
        assert connected(graph,n,m).all() and at(fr.ok,graph).all()
        kl=((true_z-z)*p).sum(axis=(1,2))+ln-true_ln
        graph_log_mass=at(raw,graph).sum(1)
        assert kl.min()>-1e-10 and np.all(best>=graph_log_mass)
        d[arm]=dict(kl_per_edge=kl/(2*m),
              expected_role=at(p,role).mean(axis=1),
              observed_role=(role==g).mean(axis=1),
              role_vector_invalid=~connected(role,n,m),
              exact_graph_observed=(graph==g).all(1),
              graph_ratio=np.exp2(graph_log_mass-best),
              expected_graph=np.exp(graph_log_mass*math.log(2)-true_ln),
              graph_optimal=graph_log_mass==best)
    return d

def collect(held,archive,states_path):
    assert H(archive)==NPZ and H(states_path)==STATES
    states=json.loads(states_path.read_bytes())
    assert len(states)==36 and all(r['converged']for r in states.values())
    results={};gates={}
    with np.load(archive,allow_pickle=False)as forecasts:
        assert len(forecasts.files)==1080
        for seed,sets in M.load(held,'held').items():
            res={}
            for ti,teacher in enumerate(G.TEACHERS):
                obj=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
                for fr,labels in sets:
                    d=evaluate(fr,labels[:,ti],teacher,forecasts,seed,states)
                    for arm,values in d.items():
                        for col,v in values.items():
                            obj['all'][arm][col].extend(v)
                            for style in ('flat','mixed'):
                                obj[style][arm][col].extend(v[fr.style==style])
                            obj[f'{fr.n}_{fr.m}'][arm][col].extend(v)
                res[teacher]={s:{ar:{k:float(np.mean(v)) for k,v in vals.items()}for ar,vals in sub.items()} for s,sub in obj.items()}
            results[seed]=res
            a=res['main']['all'];b=res['interaction']['all']
            controls=G.ARMS[1:]
            dkl=min(a[x]['kl_per_edge'] for x in controls)-a['joint']['kl_per_edge']
            drole=a['joint']['expected_role']-max(a[x]['expected_role'] for x in controls)
            dint=b['joint']['expected_role']-max(b[x]['expected_role'] for x in controls)
            gates[seed]=dict(main_KL_advantage=dkl,main_expected_role_advantage=drole,
              interaction_expected_role_advantage=dint,passed=dkl>=.01 and drole>=.01 and dint>=-.01)
    return dict(scores=results,gates=gates,passed=all(g['passed']for g in gates.values()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int)
    p.add_argument('--held',type=Path);p.add_argument('--archive',type=Path);p.add_argument('--state-file',type=Path);a=p.parse_args()
    d=collect(a.held or a.out.with_name('d12xa3-cgdata.held.jsonl'),a.archive or a.out.with_name('d12xa3-cgpred.npz'),a.state_file or a.out.with_name('d12xa3-cgfit.states.json'))
    report=dict(route='one CG3 score vs five predeclared controls and known-teacher oracle',source_sha=H(Path(__file__)),npz=NPZ,states=STATES,held=M.HASH['held'],**d)
    a.out.write_text(json.dumps(report,indent=1,sort_keys=True,allow_nan=False))

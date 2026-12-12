"""Public replay: earlier TRAIN-induced bytes, finite certificates; optionally fit fresh CPU models."""
from pathlib import Path
from hashlib import sha256
import argparse,json
import d12xar_bridge_data as D
import d12xar_bridge_core as C
import d12xar_bridge_width as W

def check_world(index,ref=None):
    a,b,key=D.WORLDS[index]
    source,dest=D.induce(a,b)
    cert,train,panel=D.audit(a,b,key,source,dest)
    if ref is not None:
        assert all(cert[k]==ref[k]for k in cert)
        assert sha256(source+dest.values).hexdigest()==ref['compiled_sha']
    return source,dest,train,panel,cert

def learn(source,dest,observations,arm,seed):
    """No held labels, source images, hidden ABI, candidate support or oracle arguments."""
    import d12xar_bridge_model as M
    train=[(*C.cell(source,x),y)for x,y in observations]
    w,loss=M.fit(dest,train,arm,seed)
    predictions={arm:M.probabilities(dest,arm,w)}
    if arm=='permutation'and all(o==C.operations(dest)['minus']for i,j,o,r,y in train):
        predictions['sym']=M.probabilities(dest,arm,w,True)
    return predictions

def trial(index,source,dest,train,panel,ref=None):
    import d12xar_bridge_metrics as G
    import d12xar_bridge_model as M
    states={}
    for k in D.REGIMES:
        s={}
        for arm in M.ARMS[index:]+M.ARMS[:index]:
            s.update(learn(source,dest,train[k],arm,M.INITS[index]))
        states[k]=s
    # Now, and only now, compute compatible-world reference and metrics.
    views={k:[C.cell(source,x)for x,y in rows]for k,rows in panel.items()}
    result={}
    for k in D.REGIMES:
        worlds=C.solve(dest,C.constraints(source,dest,train[k]))
        law=G.fixed(dest,worlds);sc={}
        for name,(raw,q,single)in states[k].items():
            r=dict(scores=G.evaluate(dest,views,raw,law,k))
            if k=='full'and len(q):
                r['unique_MAP_true']=sum(q==q.max())==1 and C.MAPS[int(q.argmax())]==worlds[0]
                r['single_mode_correct']=int(sum(single.argmax(-1)==worlds[0]))
            sc[name]=r
        for name,arr in [('exact',law),('identity',G.fixed(dest,(C.N,))),('isomorphism',G.fixed(dest,C.isomorphisms(source,dest)))]:
            sc[name]=dict(scores=G.evaluate(dest,views,arr,law,k))
        gate=G.full_gate(sc)if k=='full'else G.cal_gate(sc)
        result[k]=dict(gates=gate,novel6={name:{op:{key:row[key]for key in ('n','set_exact','accepted','safe_accepted','maxTV','point_correct')}
            for op,row in v['scores']['novel6'].items()}for name,v in sc.items()})
    return result
def main(do_fit=False):
    receipt=Path(__file__).with_name('summary.json')
    report=json.loads(receipt.read_text())if receipt.exists()else None
    if report:
        for k,h in report['scripts'].items():assert sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()==h
    if do_fit:
        import d12xar_bridge_model as M
        M.setup()
    width=W.certify()
    print('triples:',len(width['triple_replacements']),'lower/upper:',width['mixture_leq3_TV_lower_bound'],width['mixture4_map_TV_float'])
    for index in range(3):
        source,dest,train,panel,cert=check_world(index,report['worlds'][index]if report else None)
        print(index,cert['same_field_isomorphisms'],cert['isomorphism_is_task_map'],{k:v['worlds']for k,v in cert['regimes'].items()})
        if do_fit:print(json.dumps(trial(index,source,dest,train,panel),sort_keys=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fit',action='store_true');main(p.parse_args().fit)


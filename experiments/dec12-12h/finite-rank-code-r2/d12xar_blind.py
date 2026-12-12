"""Receipt-bound, input-only batch adapter; no fold label or role metadata.
Run in a fresh CPU process. All 48 archives must match the preregistration
and all public fixture scores exactly before unknown text is processed.
"""
from pathlib import Path
from hashlib import sha256
import sys,json,re,platform
ROOT=Path(__file__).resolve().parent
SOURCE={
 'orbit_code':'57a52c057d5ac7057e784987a210cfe9251667ecd6d0a911c495b659a5fcdc0a',
 'orbit_distance':'802a3e0ad7b87d374aaefcd2655b31a8b863dcd54b0a4cb1f235d639c1943cca',
 'symbol':'ba44388aec900050bd8a93ab2cfe7ce55d00f187b88158b50869e1a043c9a140',
 'study_data':'0e3692b3b69d27b9750bf830177cec4b121bba4eed428d8bf18e73052d3b0059',
 'rank_learn':'afdc53fec437b256a2c6abc2133e0f7bc456e34f69468487f16091c4aa0ab982',
 'action_control':'fe838887b37be10a161d91f74dfb321e210397558bcfda688edc375c41c38495'}
PIN='0ebe7c2c7e90a4779afbc6ef97f7141c4cf499feae6e5bb579691abd46372b75'
def verify():
    if not __debug__:raise RuntimeError('verification requires assertions')
    for k,v in SOURCE.items():
        path=ROOT/('d12xar_'+k+'.py')
        if sha256(path.read_bytes()).hexdigest()!=v:raise RuntimeError('source drift: '+k)
verify()
import d12xar_action_control as C
L=C.L
def tokenize(text):
    if not isinstance(text,str)or not text.strip():raise ValueError('non-empty text required')
    return tuple(re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]",text.lower().replace('’',"'")))

def frozen(ledger):
    # Call once per process; setup sets torch intraop and interop threads.
    ledger=Path(ledger)
    L.setup()
    verify()
    b=(ledger/'d12xar-action-pre.json').read_bytes()
    if sha256(b).hexdigest()!=PIN:raise ValueError('wrong metadata')
    info=json.loads(b);assert info['gate']=={'action':True,'rank':False}
    assert info['config'][:3]==[platform.python_version(),L.torch.__version__,L.np.__version__]
    dev=C.styledev()
    assert L.R.digest(dev)==info['dev_pin']
    assert all(tokenize(' '.join(r[0]))==r[0]for r in dev)
    sets={k:C.trainrows(k)for k in range(4)}
    assert L.R.digest(list(sets.values()))==info['train_pin']
    matrix={}
    for k,tr in sets.items():
        selected=[r for r in dev if C.block(r[1])==k]
        matrix[k]=L.matrix(tr,selected)[len(tr):]
    models={}
    for m in info['records']:
        k,seed,arm=[m[j]for j in ('k','seed','arm')]
        path=C.foldpath(ledger/'d12xar-prospective.private',k,seed,arm)
        model,words=C.restore(path,m['state'],m['width'])
        output=C.projections(model,matrix[k],arm,words)
        assert C.identity(output)==m['predicted']
        models[k,seed,arm]=model,words
    assert len(models)==48
    def batch(texts):
        # Features use only training vocabulary; no transductive statistics.
        rows=[(tokenize(x),)for x in texts]
        feats={k:L.matrix(tr,rows)[len(tr):]for k,tr in sets.items()}
        out=[]
        for (k,seed,arm),(net,words)in models.items():
            z=C.projections(net,feats[k],arm,words)
            out.append(dict(k=k,seed=seed,arm=arm,plans=[list(L.REPS[j])for j in z[:,1].argmax(1)],
                            raw_sha=C.identity(z)))
        return out
    return batch

CONTRACT=('Lock all 48 complete prediction arrays before opening labels. Retrospective routing for evaluation only: choose k=(u-(v if v<4 else {4:1,5:3}[v]))%4 for each reference. '
          'Compare exact signed partial functions, not plan spelling or observed values. Primary action vs rank, frequency and direct on 288 independent-style views; >=100 exact, >=5 over each and more two-style complete pairs, each seed. '
          'A pair means the same p in both styles. Grouped by 144 syntactic programs, not independent samples. Research formal task only, no promotion to natural use.')


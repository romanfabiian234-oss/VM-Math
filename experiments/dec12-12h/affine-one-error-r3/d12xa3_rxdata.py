"""RX1: reproducible observation-counting workload. No model, answer key or natural data."""
import argparse,itertools,platform,json,random
from pathlib import Path
from hashlib import sha256
H=lambda p:sha256(p.read_bytes()).hexdigest()
SEEDS=(109,1229)
SIZES=(8,32,128,512)
STYLES=('chain','cycle','mixed')
CHANNEL=('clean','single','impossible','double','erase','erase_single')
LOCK=dict(task='Known vertices and edge-specific coefficients. Counts of latent sign vectors matching exactly 0 or exactly 1 observed answer incorrectly. Erased answers ignored. A reported unique witness is only within that contract.',
    scope='Four truth-table rows for each admitted observation: allow empty, singleton, affine two-cell and full; refuse 3-cell even if its deletion could be the one error. Unique pairs, directed or absolute. Extraneous graph structure not supplied.',
    generation='CPython random.Random RX1 indexed strings. Reproduce order from source. No unrecorded split or filtering. Small fixtures include equal or zero coefficients, impossible or missing signals. No natural language.',
    test='Direct enumeration of all signs through n8; large compare strong DSU and rollback. Check candidate-restricted deletion, logical double pins, A1 and A0. No tuning or deployment.',
    timing='CPU, begin from typed tuples already parsed from JSON. Include validation, truth tables, fit-free processing, counts and optional unique witness. Initial untimed pack per method and cell; five paired rotated warm trials per 12-row cell. Compare against rebuild on DSU basis+first-conflict only, noncandidate base compiled once; not all-M replay.',
    gate='No adoption. Material speed headroom only if all exact outputs match and rollback at least 2x faster at each n128 and n512 aggregated over all three styles (sum cell medians). Report slower cells too.')
def display(row,s):
    i,j,u,v,A,b=row
    d=A+s[i]*u-s[j]*v
    return d if b else abs(d)
def instance(n,style,channel,seed):
    rng=random.Random(f'RX1/{n}/{style}/{channel}/{seed}')
    z=[rng.choice((-1,1))for _ in range(n)]
    vertices=list(range(n));rng.shuffle(vertices)
    pairs=[(vertices[t],vertices[t+1])for t in range(n-1)]
    if style!='chain':pairs.append((vertices[-1],vertices[0]))
    if style=='mixed':pairs.extend((vertices[t],vertices[(t+2)%n])for t in range(n))
    edges=[]
    for h,(i,j)in enumerate(pairs):
        u=rng.randint(16,40);v=rng.randint(1,11)
        signed=h==0 or (style=='cycle' and h==n//2)or (style=='mixed'and h%7==3)
        A=rng.choice((0,0,v,-v,u,-u,u+v))if style=='mixed'else 0
        x=(i,j,u,v,A,signed)
        edges.append(x+(display(x,z),))
    rng.shuffle(edges)
    ids=list(range(len(edges)));rng.shuffle(ids)
    if 'erase'in channel:
        for _ in range(len(ids)//8):
            j=ids.pop();edges[j]=edges[j][:-1]+(None,)
    if 'single'in channel:
        h=ids.pop();a=edges[h][:-1];z[a[0]]*=-1
        edges[h]=a+(display(a,z),)
        if edges[h][-1]==display(a,[-u if q==a[0]else u for q,u in enumerate(z)]):
            z[a[1]]*=-1
            edges[h]=a+(display(a,z),)
    if channel in ('impossible','double'):
        for _ in range(1+int(channel=='double')):
            j=ids.pop();edges[j]=edges[j][:-1]+(9999,)
    return edges
def cases():
    for n,style,c,s in itertools.product(SIZES,STYLES,CHANNEL,SEEDS):
        yield [n,style,c,s,instance(n,style,c,s)]
def controls():
    for n in range(2,8):
        for i in range(80):
            rng=random.Random(f'RX1/control/{n}/{i}')
            pairs=list(itertools.combinations(range(n),2));rng.shuffle(pairs)
            z=[rng.choice((-1,1))for _ in range(n)];edges=[]
            for a,b in pairs[:rng.randint(0,len(pairs))]:
                u=rng.randrange(4);v=rng.randrange(4);A=rng.randint(-3,3)
                row=(a,b,u,v,A,rng.choice((True,False)))
                y=rng.choice((None,0,9999,display(row,z),display(row,z),display(row,z)))
                edges.append(row+(y,))
            yield [n,'control','truth',i,edges]
def records(gen):
    for row in gen():yield json.dumps(row,separators=(',',':')).encode('ascii')+b'\n'
def generate(out):
    files={}
    for label,gen in [('timing',cases),('controls',controls)]:
        dest=out.with_suffix('.'+label+'.jsonl')
        with dest.open('xb')as f:
            for b in records(gen):f.write(b)
        count=0
        with dest.open('rb')as f:
            for b in records(gen):
                assert b==f.readline();count+=1
            assert f.read()==b''
        files[label]=dict(bytes=dest.stat().st_size,rows=count,sha=H(dest))
    return dict(route='RX1 arithmetic observation family; byte verification only',source_sha=H(Path(__file__)),files=files,lock=LOCK,python=platform.python_version())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads');a=p.parse_args()
    a.out.write_text(json.dumps(generate(a.out),sort_keys=True,indent=1))

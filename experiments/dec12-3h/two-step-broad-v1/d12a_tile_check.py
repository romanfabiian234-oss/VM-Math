"""One-thread end-to-end attention to *raw* requests: includes every refusal."""
from d12a_microbatch_check import metrics,argparse,Path,time,hashlib,torch,json,core
from d12a_tiled_cpu import Tiled
def test(ms,test):
    b=test.read_bytes()
    if hashlib.sha256(b).hexdigest()!='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14':
        raise ValueError('test pin mismatch')
    texts=[json.loads(x)['question'] for x in b.splitlines()]
    srv=Tiled(ms)
    stats={};failures=0
    def call(arm,part):
        if arm=='service':return srv._call(part,'integer','path',False,'auto')
        if arm=='unsorted':return srv._tile(part,'integer','path',False,False)
        return srv.predict(part)
    arms=('service','unsorted','sorted')
    for size in (16,32,64,128):
        for arm in arms:
            for j in range(3):call(arm,texts[:size])
        cpu={a:[] for a in arms};wall={a:[]for a in arms}
        diffs=0;accepted=0
        for j,i in enumerate(range(0,len(texts),size)):
            case=texts[i:i+size]
            forecasts={}
            for k in range(3):
                a=arms[(j+k)%3]
                w=time.perf_counter_ns();c=time.process_time_ns()
                r=call(a,case)
                cpu[a].append(time.process_time_ns()-c);wall[a].append(time.perf_counter_ns()-w)
                forecasts[a]=r
            diffs+=sum(not (l==m==r)for l,m,r in zip(*forecasts.values(),strict=True))
            accepted+=sum(r['status']=='research_candidate'for r in forecasts['sorted'])
        if accepted!=719:raise ValueError('strict profile changed')
        def report(clk):
            return dict(speed_vs_prior=sum(clk['service'])/sum(clk['sorted']),
                speed_vs_unsorted=sum(clk['unsorted'])/sum(clk['sorted']),ms={x:metrics(y) for x,y in clk.items()})
        failures+=diffs
        stats[size]=dict(cpu=report(cpu),wall=report(wall),raw=len(texts),accepted=accepted,changed=diffs)
    extra=0
    for i in range(0,len(texts),127):
        batch=list(reversed(texts[i:i+127]))
        prior=srv._call(batch,'nonnegative_final','function',False,'packed')
        other=srv.predict(batch,domain='nonnegative_final',pooling='function')
        extra+=sum(a!=b for a,b in zip(prior,other,strict=True))
    return dict(route='raw_bucketed_service',stats=stats,changed=failures,extra_reversed_support=extra,raw=len(texts),
        note='Five mean_domain models, single CPU thread. Includes parsing, matched refusals, exact signed decoding, input order restoration and final partial request. Service is the previously optimized auto backend; unsorted splits into groups of eight only, sorted additionally stratifies by parsed token length. Reversed requests of 127 compared with packed under opt-in support, untimed.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',nargs=2,action='append',metavar=('ARCHIVE','SHA256'),required=True)
    p.add_argument('--test',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if len(a.model)!=5:raise ValueError('expected five CPU models')
    ms=[core.Virtual.from_archive(Path(f).read_bytes(),s)for f,s in a.model]
    print(json.dumps(test(ms,a.test),sort_keys=True))

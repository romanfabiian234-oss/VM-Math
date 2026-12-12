"""Within-trajectory FP32 parameter averaging for the joined VM-Math update.
No extra labels, optimization steps, forward passes or test-time ensemble
are needed to build the candidate instead of saving the last iterate.
"""
import torch,copy
from d12a_joined_update import core,setup,draw,update,encode_batches

def fit(state,seed,progress=None):
    net,opt,rng=setup(state,seed)
    snapshots=[]
    for i in range(1,541):
        loss=update(net,opt,state,draw(state,rng),True)
        if i>=270 and i%45==0:
            snapshots.append(copy.deepcopy(net).eval())
        if progress and i%45==0:progress(i,loss)
    if len(snapshots)!=7:raise RuntimeError('bad trajectory')
    avg=copy.deepcopy(net).eval()
    avg.load_state_dict({k:torch.stack([m.state_dict()[k] for m in snapshots]).mean(0) for k in net.state_dict()})
    return snapshots,avg
def train(train_path,seed):
    if seed not in core.SEEDS:raise ValueError('unregistered seed')
    T,A=core.prepare(train_path)
    state=encode_batches(T,A,'mean_domain')
    return fit(state,seed)[1],state[0]

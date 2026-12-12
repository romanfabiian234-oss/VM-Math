"""Public CPU replay module for the R2 formal and natural comparisons.

See TRAIN-EXPERIMENTS.md for dependency placement. No corpus is
distributed. Formal control, prospective and order stages run without a
corpus. No private state, infrastructure, held panels or internet required.
"""
from pathlib import Path
import argparse,json,tempfile
import d12xar_action_control as C
import d12xar_sentence_control as M
R=C.R;L=C.L
def run(stage,train=None):
    skip=lambda history:None
    if stage=='structure':
        rows=R.synthetic();dev=C.styledev();pairs=M.Q.clauses()
        assert len(rows)==864 and len(dev)==288 and len(pairs)==576
        return dict(syntax=len(rows),prospective=len(dev),paired=len(pairs),
            training_pin=R.digest([C.trainrows(k)for k in range(4)]),dev_pin=R.digest(dev),pairs=R.digest(pairs),
            controls=M.controls(),high_level='Purely formal intervention and matched temporal counterexamples.')
    if stage=='prospective':
        L.setup()
        with tempfile.TemporaryDirectory()as tmp:
            result=C.run(Path(tmp)/'weights',skip)
            result.pop('records')
            return result
    if stage=='order':
        result=M.run(skip);result.pop('history')
        return result
    if train is None:raise ValueError('Supply pinned upstream TRAIN')
    if stage=='data':return R.run(train)
    if stage in ('formal','natural'):
        L.setup()
        result=L.study(train,stage,skip)
        result.pop('records')
        return result
    if stage=='chart-check':
        import d12xar_chart_check_v2 as V
        return V.run(train)
    if stage=='chart':
        import d12xar_symbol_loss as J
        L.setup()
        result=J.run(train,skip,lambda k,array:None)
        result.pop('history')
        return result
    raise ValueError('unknown stage')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',default='structure',choices=['structure','prospective','order','data','formal','natural','chart-check','chart'])
    p.add_argument('--train',type=Path)
    a=p.parse_args();print(json.dumps(run(a.stage,a.train),indent=2,sort_keys=True))

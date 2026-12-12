"""VM-Math opt-in microbatch API for compatible FP32 mean-mode archives.

Keep the original models immutable after constructing Service. CPU tests use
one thread and five models. The mixed backend is for two through eight accepted
prompts. Larger batches use the original packed baseline; one uses the original
single-item fusion. The route changes only scheduling and arithmetic order.
"""
from d12a_mixed_cpu import Mixed
from d12a_plain_integer import normalize
import d12a_projection_runtime as runtime

class Service:
    def __init__(self,models):
        self.models=tuple(models)
        self.engine=Mixed(self.models)

    def predict(self,texts,*,domain='integer',pooling='path',grouped_thousands=False):
        return self._call(texts,domain,pooling,grouped_thousands,'auto')

    def _call(self,texts,domain,pooling,grouped_thousands,implementation):
        runtime._policy(domain,pooling)
        if type(texts) not in (list,tuple) or not 1<=len(texts)<=128:
            raise ValueError('expected 1 to 128 prompts')
        if type(grouped_thousands) is not bool:raise ValueError('explicit grouping policy required')
        out=[None]*len(texts);items=[];loc=[]
        for i,text in enumerate(texts):
            try:parsed=normalize(text,grouped_thousands=grouped_thousands)[1]
            except ValueError as exc:out[i]=dict(status='abstain',reason=str(exc));continue
            items.append(parsed);loc.append(i)
        if not items:return out
        if implementation=='auto':
            implementation='single' if len(items)==1 else ('micro' if len(items)<=8 else 'packed')
        if implementation=='single':
            scores=[self.engine.logits(s) for s in items]
        elif implementation=='micro':
            scores=self.engine.scores(items)
        elif implementation=='packed':
            scores=runtime.logits(self.models,items)
        else:raise ValueError('unknown engine')
        for i,(h,values,z) in zip(loc,scores,strict=True):
            p,y=runtime.decode(values,z,domain,pooling)
            out[i]=dict(status='research_candidate',slots=values,implicit_atom=h,domain=domain,pooling=pooling,
                 models=len(self.models),plan=p,checked_integer_answer=y)
        return out

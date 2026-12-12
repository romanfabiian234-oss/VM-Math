"""Optional large-batch CPU service for heterogeneous prompt lengths.
Sort only *within* one request; no prompt or response is retained by this layer.
Keep model weights read-only. Assumptions and output schema match Service."""
from d12a_microbatch import Service,normalize,runtime

class Tiled(Service):
    def predict(self,texts,*,domain='integer',pooling='path',grouped_thousands=False):
        return self._tile(texts,domain,pooling,grouped_thousands,True)

    def _tile(self,texts,domain,pooling,grouped_thousands,sort):
        runtime._policy(domain,pooling)
        if type(texts) not in (list,tuple) or not 1<=len(texts)<=128:
            raise ValueError('expected 1 to 128 prompts')
        if type(grouped_thousands) is not bool:raise ValueError('explicit grouping policy required')
        out=[None]*len(texts);accepted=[]
        for i,text in enumerate(texts):
            try:parsed=normalize(text,grouped_thousands=grouped_thousands)[1]
            except ValueError as exc:out[i]=dict(status='abstain',reason=str(exc));continue
            accepted.append((i,parsed))
        if sort and len(accepted)>8:accepted.sort(key=lambda x:len(x[1][0]))
        for k in range(0,len(accepted),8):
            idx,items=zip(*accepted[k:k+8])
            scores=[self.engine.logits(items[0])] if len(items)==1 else self.engine.scores(items)
            for i,(h,values,z) in zip(idx,scores,strict=True):
                p,y=runtime.decode(values,z,domain,pooling)
                out[i]=dict(status='research_candidate',slots=values,implicit_atom=h,domain=domain,pooling=pooling,
                    models=len(self.models),plan=p,checked_integer_answer=y)
        return out

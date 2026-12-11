"""Read-only preflight for known classes of VM-Math launch/reporting errors."""
import argparse,ast,json
from pathlib import Path
from collections import Counter
from experiment_queue import atomic

def in_scope(f):
    out=[]
    def walk(n):
        if n is not f and isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda,ast.ListComp,ast.SetComp,ast.DictComp,ast.GeneratorExp)):
            return
        out.append(n)
        for child in ast.iter_child_nodes(n):walk(child)
    walk(f);return out
def names(n):
    if n is None:return set()
    return {x.id for x in ast.walk(n) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}
def inspect(path,args=()):
    data=path.read_text()
    try:T=ast.parse(data,filename=path.name)
    except SyntaxError as e:return [{'type':'syntax_error','line':e.lineno}]
    findings=[]
    for f in T.body:
        if not isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
        S=in_scope(f);reads=[]
        req=set()
        for node in S:
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
                if any(k.arg=='required' and isinstance(k.value,ast.Constant) and k.value.value is True for k in node.keywords):
                    flags={a.value for a in node.args if isinstance(a,ast.Constant) and isinstance(a.value,str) and a.value.startswith('--')}
                    req|=flags
            if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='parse_args':
                for t in node.targets:
                    if isinstance(t,ast.Name):reads.append((t.id,node.lineno))
        if not reads:continue
        present={x.split('=',1)[0] for x in args if x.startswith('--')}|{'--threads'}
        for fl in sorted(req-present):findings.append(dict(type='missing_required_flag',flag=fl))
        for name,line in reads:
            stores=[n.lineno for n in S if isinstance(n,ast.Name) and n.id==name and isinstance(n.ctx,ast.Store) and n.lineno>line]
            for n in S:
                if isinstance(n,ast.Attribute) and n.attr=='out' and isinstance(n.value,ast.Name) and n.value.id==name:
                    bad=[v for v in stores if v<n.lineno]
                    if bad:findings.append(dict(type='namespace_reassignment_before_output',line=min(bad),output_line=n.lineno))
    return findings

def job(manifest):
    for root in json.loads(manifest.read_text())['jobs']:
        yield root['id'],Path(root['script']),root.get('args',[])
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path);p.add_argument('--check',type=Path)
    args=p.parse_args()
    if args.check:
        rows=[dict(job=i,findings=inspect(s,a)) for i,s,a in job(args.check)]
        print(json.dumps(rows));raise SystemExit(int(any(x['findings'] for x in rows)))
    assert args.out
    failed={
        'v561-folio-quantifier-source':'missing_required_flag',
        'v585-exact-monge-sampling':'namespace_reassignment_before_output',
        'v600-expert-language-scope-audit':'syntax_error',
        'v610-verified-cubic-scope':'namespace_reassignment_before_output',
    }
    good={'v562-folio-quantifier-source-verified','v586-verified-monge-sampling','v601-expert-language-scope-verified','v612-final-cubic-scope-certificate'}
    known_other={'v544-typed-temporal-bounds','v587-expert-implicit-branch','v603-ellipsoid-plane-conditional'}
    C=Counter()
    for id,expected in failed.items():
        m=Path('experiments')/(id+'.json')
        row=next(job(m));f=inspect(row[1],row[2])
        assert any(x['type']==expected for x in f)
        C['historical_detectable_false_launches']+=1
    failed_twice=next(job(Path('experiments/v609-cubic-discriminant-role-scope.json')))
    assert any(x['type']=='namespace_reassignment_before_output' for x in inspect(failed_twice[1],failed_twice[2]))
    C['latent_output_failure_in_otherwise_early_aborted_job']+=1
    for id in good|known_other:
        m=Path('experiments')/(id+'.json')
        row=next(job(m))
        assert not inspect(row[1],row[2])
        C['working_controls_no_false_alarm' if id in good else 'out_of_scope_failures_no_claim']+=1
    atomic(args.out,dict(route='read_only_vm_launch_report_preflight',checks=C,
       limits='Non-authoritative suggestions only; compile/argparse static inspection and likely namespace shadowing in straight-line lexical ordering, not a full Python data-flow proof. Does not change or bypass dispatcher authorization, dependencies, clock, canonically preserved failures, or resource caps. Cannot catch semantic/math assertions or host process deaths. For a new reviewed experiment run argv preflight before submitting the signed local proposal.'))
if __name__=='__main__':main()

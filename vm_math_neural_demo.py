"""Opt-in frozen neural demo; no exact arithmetic fallback or default-model changes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent
DIGIT=ROOT/'checkpoints/neural-digit37-pairs.npz'
DIGIT_SHA='4d018d7639cae1b816f6f8aea5864d917469443b85cd887727d12668cad6734b'
PLANNER=ROOT/'checkpoints/cross-sentence-attention-v49-fit-active-37-step650-weights.npz'
PLANNER_SHA='e2598df0a964f498421ebe348e5a4a2c3010e3cb36ba37425cfb2fa74c9cae14'
UNSUPPORTED=re.compile(r'[0-9][.,:/-][0-9]|[0-9]\s*[%‰/]|(?<![0-9])-\s*[0-9]|[A-Za-z][0-9]|[0-9][A-Za-z]')


def direct(digits,plan,executor=None):
    from vm_neural_grounded_pipeline import execute_learned,load_executor
    net=executor if executor is not None else load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    return {'mode':'explicit_plan','plan_source':'caller_supplied','executor_sha256':DIGIT_SHA,
            **execute_learned(net,digits,plan)}


def candidate(text,planner=None,executor=None):
    import torch
    from neural_cross_sentence_attention_v49 import collate,choose_dynamic
    from train_neural_cross_sentence_attention_v49 import load_model
    from neural_transfer_story import tokenize
    from audit_feasible_depth_v39 import legal_cap
    if not isinstance(text,str) or not text.strip() or len(text)>3500 or UNSUPPORTED.search(text):
        return dict(mode='experimental_raw_text',status='refused',reason='unsupported_number_notation_or_text_size',
                    answer=None,exact_fallback=False)
    words,ids,*_=tokenize(text)
    digits=[int(words[i]) for i in ids]
    if not (3<=len(digits)<=5 and len(set(digits))==len(digits) and max(digits)<=127 and len(words)<=192):
        return dict(mode='experimental_raw_text',status='refused',reason='outside_bounded_distinct_number_scope',
                    answer=None,exact_fallback=False)
    if planner is None:
        if sha256(PLANNER.read_bytes()).hexdigest()!=PLANNER_SHA:
            raise ValueError('experimental planner checkpoint hash differs')
        planner,_=load_model(PLANNER)
    b=collate([text])
    if int(b['num_mask'].sum())!=len(digits):raise ValueError('visible numeral inventory differs')
    h=planner.depth.register_forward_hook(lambda _,args,v:legal_cap(v,len(digits)))
    try:
        with torch.inference_mode():outs=planner(**b,dynamic=True)
    finally:
        h.remove()
    decision=choose_dynamic(outs,num_count=len(digits))
    out=direct(digits,decision['plan'],executor)
    return {**out,'mode':'experimental_raw_text','plan_source':'frozen_learned_planner',
        'status':'candidate' if out['status']=='ok' else out['status'],
        'candidate_only':True,'visible_numbers':digits,'predicted_plan':decision['plan'],
        'actual_recurrent_steps':decision['actual_steps'],'planner_sha256':PLANNER_SHA}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--digits',help='JSON list of nonnegative numeric literals; also supply --plan')
    group.add_argument('--text',help='experimental interpretation of short English text; may give a wrong candidate')
    p.add_argument('--plan',help='JSON sequence [first index,operator,next index,operator,last index,...]; indices are 0-based')
    a=p.parse_args()
    if (a.digits is not None)!=(a.plan is not None):p.error('--digits and --plan go together')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=direct(json.loads(a.digits),json.loads(a.plan)) if a.digits is not None else candidate(a.text)
    print(json.dumps(out,indent=2,allow_nan=False))

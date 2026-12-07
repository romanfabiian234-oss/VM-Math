"""Optional inference-only comparison on the same prompts; never used for training."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import time
import urllib.request

from tasks import SPLITS,panel
from vmmath import parse,execute,load_model,features,predict,OPS
import numpy as np

PARSER = re.compile(r"\s*(?:final:\s*)?([+-]?\d{1,70}(?:/\d{1,70}|\.\d{1,70})?)\s*", re.I)
SYSTEM = ("Solve the following arithmetic steps in order. The running value is the current result. "
          "Do not explain. Return only the exact final integer or reduced fraction.")


REASON_SYSTEM = ("Solve by tracking one exact rational running value per operation. "
                 "For subtract X from Y, compute Y minus X. Do not round or use floating point. "
                 "Show your steps, then put exactly one integer or reduced fraction on the last line as Final: value.")
FINAL = re.compile(r"(?im)^\s*Final:\s*([+-]?\d{1,70}(?:/\d{1,70}|\.\d{1,70})?)\s*$")


def request(url,data,timeout=60):
    obj = urllib.request.Request(url,data=json.dumps(data).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(obj,timeout=timeout) as r:
        return json.load(r)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port",type=int,required=True)
    ap.add_argument("--label",required=True)
    ap.add_argument("--n-per-split",type=int,default=4)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--model",type=Path,default=Path("checkpoints/recurrent.npz"))
    ap.add_argument("--reason",action="store_true")
    ap.add_argument("--resume",action="store_true")
    a=ap.parse_args()
    system=REASON_SYSTEM if a.reason else SYSTEM
    p,meta=load_model(a.model)
    partial=a.out.with_suffix(".partial")
    rows=json.loads(partial.read_text()) if a.resume else []
    cases=[(split,t) for split in list(SPLITS)[1:] for t in list(panel(split))[:a.n_per_split]]
    if len(rows)>len(cases) or any((old["split"],old["prompt"],old["expected"]) != (split,t.prompt,t.answer)
                                 for old,(split,t) in zip(rows,cases)):
        ap.error("partial run does not match the panel")
    prior=len(rows)
    if partial.exists() and not a.resume:
        ap.error("partial run already exists; use --resume with the same model and prompt")
    for split,t in cases[prior:]:
            start,steps=parse(t.prompt)
            pred,_,_=predict(p,np.stack([features(s,meta["style"]) for s,_ in steps]),meta["depth"])
            try:
                vm=str(execute(start,[(OPS[i],r[1]) for i,r in zip(pred,steps)]))
            except ZeroDivisionError:
                vm=None
            begin=time.perf_counter()
            raw=""
            error=None
            counts={}
            try:
                resp=request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                    {"model":a.label,"temperature":0,"seed":411,"max_tokens":192 if a.reason else 128,
                     "messages":[{"role":"system","content":system},{"role":"user","content":t.prompt}]})
                raw=resp["choices"][0]["message"]["content"] or ""
                counts=resp.get("usage",{})
                finish=resp["choices"][0].get("finish_reason")
                match=FINAL.fullmatch(raw.strip().splitlines()[-1]) if a.reason and raw.strip() else PARSER.fullmatch(raw)
                actual=str(Fraction(match[1])) if match else None
                if finish=="length": error="output limit"; actual=None
                elif not match: error="not a bare exact answer"
            except (OSError,KeyError,ValueError,ZeroDivisionError) as exc:
                actual=None
                error=f"{type(exc).__name__}: {exc}"
            rows.append({"split":split,"prompt":t.prompt,"expected":t.answer,
                         "vm_math":vm,"local":actual,"raw":raw,"error":error,
                         "wall_seconds":time.perf_counter()-begin,"usage":counts})
            a.out.with_suffix(".partial").write_text(json.dumps(rows,indent=2)+"\n")
    result={"baseline":a.label,"system":system,"selection":"first n per frozen split",
            "n":len(rows),"resumed_prior_rows":prior,"vm_math_correct":sum(x["vm_math"]==x["expected"] for x in rows),
            "baseline_correct":sum(x["local"]==x["expected"] for x in rows),
            "baseline_seconds":sum(x["wall_seconds"] for x in rows),"rows":rows}
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    a.out.with_suffix(".partial").unlink(missing_ok=True)
    print({k:v for k,v in result.items() if k!="rows"})


if __name__=="__main__": main()

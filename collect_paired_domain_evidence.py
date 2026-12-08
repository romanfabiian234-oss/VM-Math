"""Validate local protected-gradient runs and extract publishable evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


MODES=("fixed-grad","capped-grad")
SEEDS=(37,83)
TRAIN_PIN="5ae4df0c8eba9eeaa27e0c0bc658d6802ecabf850b4580b4cb8f311a637cac69"
HELD_PIN="493d7bf19b53bcab0c731ce7b9ba16bfb69becdc65c4971dc7491991ec1aad47"
NOVEL_PIN="ca2a205162dcd7dc301bb0e6a8185f2a77c7dc34cc7720f64d5c314ef5b0561a"


def read(path):
    return json.loads(path.read_text())


def score(evaluation, novel, ag):
    return {**{k:evaluation["external"][k].get("correct",0) for k in ("gsm","svamp","asdiv")},
            "aggregate":ag["counters"]["neural"].get("correct",0),
            "external_pairs":evaluation["external"]["goal_pairs"]["both_in_pairs"],
            "held_pairs":sum(x["both_in_pairs"] for x in evaluation["held"].values()),
            "numeric_shift_pairs":sum(x["both_in_pairs"] for x in evaluation["numeric_shift"].values()),
            "new_wording_pairs":sum(x["both_in_pairs"] for x in novel.values())}


def summarize_gradient(sample):
    return {key:{"median_cos":median(coss) if (coss:=[r["alignment"][key]["cos"] for r in sample
                if r["alignment"][key]["cos"] is not None]) else None,
                 "negative_dot_rows":sum(x<0 for x in coss),
                 "median_raw_norm_ratio":median(r["alignment"][key]["synthetic_norm"]/
                                                max(r["alignment"][key]["real_norm"],1e-12) for r in sample)}
            for key in sample[0]["alignment"]}


def collect(root, state):
    result={"rows":{"gsm":1319,"svamp":1000,"asdiv":1128,"aggregate":295,
                    "external_pairs":192,"held_pairs":800,"numeric_shift_pairs":400,
                    "new_wording_pairs":400},
            "training_data_sha256":TRAIN_PIN,"held_data_sha256":HELD_PIN,
            "novel_data_sha256":NOVEL_PIN,"seeds":{}}
    aggregate=read(root/"paired-domain-aggregate.json")
    previous=read(root/"paired-transfer-aggregate.json")
    if aggregate["panel_sha256"]!=previous["panel_sha256"]:
        raise ValueError("changed Aggregate benchmark")
    result["aggregate_panel_sha256"]=aggregate["panel_sha256"]
    queue=read(state/"queue.json")
    safe_fields=("status","wall_s","peak_rss_mib","threads","attempts","started_unix","finished_unix")
    run_jobs={k:{f:v[f] for f in safe_fields if f in v}
              for k,v in queue.items() if k.startswith("paired-domain-")}
    if len(run_jobs)!=9 or any(v["status"]!="complete" for v in run_jobs.values()):
        raise ValueError("not all jobs completed successfully")
    events=[(d["started_unix"],1) for d in run_jobs.values()]+[(d["finished_unix"],-1) for d in run_jobs.values()]
    live=peak=0
    for _,offset in sorted(events):
        live+=offset
        peak=max(peak,live)
    if peak>2:
        raise ValueError("resource constraint violated")
    result["queue"]={"jobs":run_jobs,"observed_peak_processes":peak,
                     "total_span_seconds":max(d["finished_unix"] for d in run_jobs.values())-
                                          min(d["started_unix"] for d in run_jobs.values())}

    for seed in SEEDS:
        before=read(root/f"paired-transfer-eval-{seed}.json")
        now=read(root/f"paired-domain-audit-{seed}.json")
        before_novel=read(root/f"paired-transfer-novel-{seed}.json")
        novel=read(root/f"paired-domain-novel-{seed}.json")
        if (before["held_file_sha256"]!=HELD_PIN or now["held_file_sha256"]!=HELD_PIN
                or before_novel["novel_sha256"]!=NOVEL_PIN or novel["novel_sha256"]!=NOVEL_PIN):
            raise ValueError("changed held inputs")
        block=result["seeds"][str(seed)]={}
        for ev,nv,agg,stem in [(before,before_novel,previous,"paired-transfer"),
                              (now,novel,aggregate,"paired-domain")]:
            for item in ev["results"]:
                mode=item["mode"]
                name=f"{stem}-{seed}-{mode}"
                step=read(root/name/"result.json")
                if sha256((root/name/"weights.npz").read_bytes()).hexdigest()!=item["weights_sha256"]:
                    raise ValueError("trained weights mismatch")
                a,=[m for m in agg["models"] if m["weights_sha256"]==item["weights_sha256"]]
                if step["steps"]!=850 or step["config"]["paired_source_sha256"]!=TRAIN_PIN:
                    raise ValueError("training contract changed")
                if step["weights_sha256"]!=a["weights_sha256"] or item["seed"]!=seed:
                    raise ValueError("wrong run associated with evaluation")
                n=nv["results"][name+"_weights.npz"]
                summary={"scores":score(item,n,a),"train":{k:step[k] for k in
                         ("config","steps","starting_step","wall_seconds","cpu_seconds","peak_rss_mib","weights_sha256")}}
                if mode in MODES:
                    sampled=step["history"]
                    if [r["step"] for r in sampled]!=list(range(10,851,10)):
                        raise ValueError("incomplete step telemetry")
                    scales=[r["synthetic_scale"] for r in sampled]
                    for r in sampled:
                        g=r["alignment"]["all"]
                        target=(min(1.,g["real_norm"]/g["synthetic_norm"]) if
                                mode=="capped-grad" and g["synthetic_norm"] else 1.)
                        if abs(r["synthetic_scale"]-target)>1e-9:
                            raise ValueError("invalid scale")
                    summary.update(gradient={"samples":len(scales),"median_scale":median(scales),
                                  "steps_sampled_with_cap":sum(s<1 for s in scales),
                                  "first_100_median_scale":median(scales[:10]),
                                  "last_100_median_scale":median(scales[-10:]),
                                  "by_group":summarize_gradient(sampled),"last_step":sampled[-1]},
                                   counters=item,novel_counters=n,aggregate_by_length=a["by_length"])
                block[mode]=summary
        if set(block)!={"ordinary","replay",*MODES}:
            raise ValueError("missing control")
        ordinary,replay,fixed,capped=(block[m]["scores"] for m in ("ordinary","replay",*MODES))
        controls={block[m]["train"]["config"]["paired_initial_sha256"] for m in block}
        if len(controls)!=1:
            raise ValueError("different initial weights")
        block["cap_passes_gate"]=all((capped["gsm"]>=ordinary["gsm"],capped["aggregate"]>=fixed["aggregate"],
               *(2*(capped[k]-ordinary[k])>=replay[k]-ordinary[k] for k in ("svamp","asdiv"))))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("queue_state",type=Path)
    a=p.parse_args()
    print(json.dumps(collect(a.root,a.queue_state),indent=2,sort_keys=True,allow_nan=False))

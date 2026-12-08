"""Validate and collect the two-seed matched per-step reader experiment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from collect_paired_domain_evidence import score, HELD_PIN, NOVEL_PIN, TRAIN_PIN


def read(p):
    return json.loads(p.read_text())


def collect(r, evidence):
    baseline=read(evidence)
    aggregate=read(r/"step-memory-aggregate.json")
    if aggregate["panel_sha256"]!=baseline["aggregate_panel_sha256"]:
        raise ValueError("wrong Aggregate split")
    results={}
    for seed in (37,83):
        external=read(r/f"step-memory-external-{seed}.json")
        novel=read(r/f"step-memory-novel-{seed}.json")
        if external["held_file_sha256"]!=HELD_PIN or novel["novel_sha256"]!=NOVEL_PIN:
            raise ValueError("different evaluation dataset")
        block=results[str(seed)]={}
        earlier=baseline["seeds"][str(seed)]
        block["no_reader"]=earlier["fixed-grad"]["scores"]
        block["ordinary_only"]=earlier["ordinary"]["scores"]
        for mode in ("static","dynamic"):
            name=f"step-memory-{seed}-{mode}"
            run=read(r/name/"result.json")
            config=run["config"]
            if config["seed"]!=seed or config["step_reading"]!=mode or config["paired_replay"]!="fixed-grad":
                raise ValueError("unexpected training mode")
            if (config["read_parameters"]!=27649 or run["steps"]!=850 or config["paired_source_sha256"]!=TRAIN_PIN
                    or config["paired_initial_sha256"]!=earlier["fixed-grad"]["train"]["config"]["paired_initial_sha256"]):
                raise ValueError("training differs from matched contract")
            digest=sha256((r/name/"weights.npz").read_bytes()).hexdigest()
            if digest!=run["weights_sha256"]:
                raise ValueError("wrong weight artifact")
            ev,=[v for v in external["results"] if v["weights_sha256"]==digest]
            ag,=[v for v in aggregate["models"] if v["weights_sha256"]==digest]
            n=novel["results"][name+"_weights.npz"]
            block[mode]=dict(scores=score(ev,n,ag),counters=ev,novel=n,aggregate_detail=ag["by_length"],
                             train={"config":config,**{k:run[k] for k in ("steps","starting_step","wall_seconds",
                                    "cpu_seconds","peak_rss_mib","weights_sha256")},"last_step":run["history"][-1]})
    return dict(rows=baseline["rows"],held_sha256=HELD_PIN,novel_sha256=NOVEL_PIN,
                train_sha256=TRAIN_PIN,aggregate_sha256=aggregate["panel_sha256"],seeds=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("state",type=Path)
    p.add_argument("previous_evidence",type=Path)
    a=p.parse_args()
    print(json.dumps(collect(a.state,a.previous_evidence),indent=2,sort_keys=True,allow_nan=False))

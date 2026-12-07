"""Compare exact shared-offset calibration and a provably failed independence proxy."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
from time import perf_counter
import json
import resource
from measured_range import Observation,Sensor,lin_bounds,tolerance_plan,verify_sides


def run():
    summary=Counter()
    t=perf_counter()
    for seed in range(15600,15780):
        r=Random(seed)
        actual=Q(r.randrange(20,75),2)
        bias=r.choice((-1,1))*Q(r.randrange(2,8),2)
        tol=Q(1,4) if seed%2 else Q(1,2)
        e=[Q(r.choice((-1,0,1)),12) for _ in range(3)]
        sensors=[Sensor({0:1,1:1},Q(1,8),2),
                 Sensor({1:1},Q(1,8),2),
                 Sensor({0:1},Q(1,8),8),
                 Sensor({0:1},Q(3,4),1)]
        readings=[actual+bias+e[0],bias+e[1],actual+e[2],actual+Q(1,2)]
        state,fee,which,worst,_=tolerance_plan(2,(),{0:1},sensors,tol)
        assert state=="planned" and fee==4 and which==(0,1) and worst==Q(1,4)
        chosen=tuple(Observation(sensors[i].row,readings[i],sensors[i].radius) for i in which)
        got=lin_bounds(2,(),{0:1},chosen)
        assert verify_sides(2,(),{0:1},chosen,got)
        summary["shared_bias_covers_truth"]+=got.low<=actual<=got.high
        # Omitting the bias term produces a narrow but wrong answer.
        fake=lin_bounds(1,(),{0:1},[Observation({0:1},readings[0],sensors[0].radius)])
        summary["omitted_bias_misses_truth"]+=not fake.low<=actual<=fake.high
        summary["selected_fee"]+=fee
        summary["direct_tight_sensor_fee"]+=8
        summary["cases"]+=1
        # When the calibration measures its own offset, cancellation is not justified.
        incompatible=lin_bounds(3,(),{0:1},[Observation({0:1,1:1},readings[0],Q(1,8)),
                                            Observation({2:1},readings[1],Q(1,8))])
        summary["different_bias_unbounded"]+=incompatible.status=="unbounded_goal"
    return {"counts":summary,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))

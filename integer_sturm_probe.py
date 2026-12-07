"""Compare rational and integer pseudo-remainder paths as exact sequences."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from rational_sign import scale_primitive,squarefree,sturm,variation
from integer_sturm import build


def main():
    panel={}
    for size,bits in ((5,8),(9,20),(12,48)):
        time,counts=Counter(),Counter()
        for seed in range(15501,15571):
            r=Random(seed)
            p=tuple(r.randrange(-(1<<bits),1<<bits) for _ in range(size))+(r.randrange(1,37),)
            q=squarefree(p)
            result={}
            for k in ("integer","rational") if seed%2 else ("rational","integer"):
                t=perf_counter()
                c=build(q) if k=="integer" else sturm(q)
                time[k]+=perf_counter()-t
                result[k]=c
                counts[k+"_max_bits"]=max(counts[k+"_max_bits"],
                                           *(abs(v).bit_length() for f in c for v in f))
            assert result["integer"]==result["rational"]
            for _ in range(8):
                x=Q(r.randrange(-23,21),r.randrange(1,19))
                assert variation(result["integer"],x,homogeneous=True)==variation(result["rational"],x)
                counts["variation_checks"]+=1
            counts["sequence_matches"]+=1
        panel[f"{size}/{bits}"]={"counts":counts,"times_s":time}
    return {"panels":panel,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(main(),indent=2))

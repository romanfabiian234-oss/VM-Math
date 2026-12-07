"""Print selected local GGUF metadata fields without loading the model into RAM."""
import json
import struct
import sys


def info(path):
    scalar={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    with open(path,"rb") as f:
        def read(n):
            b=f.read(n)
            if len(b)!=n: raise ValueError("truncated header")
            return b
        def s(fmt): return struct.unpack("<"+fmt,read(struct.calcsize("<"+fmt)))[0]
        def string(get=True):
            k=s("Q")
            if k>100_000_000: raise ValueError("bad string size")
            if get: return read(k).decode()
            f.seek(k,1)
        def value(t,get):
            if t in scalar: return s(scalar[t])
            if t==8: return string(get)
            if t==9:
                atom,n=s("I"),s("Q")
                if n>1_000_000: raise ValueError("bad array size")
                if atom in scalar: f.seek(struct.calcsize("<"+scalar[atom])*n,1)
                elif atom==8:
                    for _ in range(n): string(False)
                else: raise ValueError("unsupported metadata array")
                return None
            raise ValueError("unsupported field")
        if read(4)!=b"GGUF" or s("I") not in (2,3): raise ValueError("unsupported GGUF format")
        tensors,n=s("Q"),s("Q")
        if n>100_000: raise ValueError("metadata limit")
        result={"tensors":tensors}
        for _ in range(n):
            name=string()
            wanted=name in {"general.name","general.architecture","general.file_type","general.size_label",
                            "general.finetune","general.basename"}
            v=value(s("I"),wanted)
            if wanted: result[name]=v
        return result


if __name__=="__main__": print(json.dumps(info(sys.argv[1]),indent=2))

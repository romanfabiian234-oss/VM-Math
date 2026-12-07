"""Exact bit masks for single and batched register provenance queries."""


def compile_program(width, steps):
    if type(width) is not int or not 1<=width<=4096:
        raise ValueError('width outside bounded representation')
    result=[]
    for dst,srcs in steps:
        if type(dst) is not int or not 0<=dst<width:
            raise ValueError('destination absent')
        mask=0
        for i in srcs:
            if type(i) is not int or not 0<=i<width:
                raise ValueError('source absent')
            mask|=1<<i
        result.append((dst,1<<dst,mask))
    return tuple(result)


def backward(compiled,width,query):
    if type(query) is not int or not 0<=query<width:
        raise ValueError('query absent')
    result=1<<query
    for _,to,frm in reversed(compiled):
        if result&to:
            result=(result^to)|frm
            if not result:
                break
    return result


def forward(compiled,width):
    values=[1<<i for i in range(width)]
    for dst,_,sources in compiled:
        refs=sources
        combined=0
        while refs:
            lowest=refs&-refs
            combined|=values[lowest.bit_length()-1]
            refs^=lowest
        values[dst]=combined
    return tuple(values)


def as_set(x):
    out=set()
    while x:
        off=x&-x
        out.add(off.bit_length()-1)
        x^=off
    return frozenset(out)

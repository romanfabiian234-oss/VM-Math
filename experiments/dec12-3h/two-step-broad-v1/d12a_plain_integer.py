"""Opt-in fail-closed unsigned integer literal boundary for VM-Math.

This layer fixes tokenization hazards, not language understanding. It cannot
prove that all quantities are present or that a question has two actions.
It accepts two through six physical slots (the two-slot case may infer an
unverified lexical constant), no signed or decimal inputs. Signed *outputs*
remain the default. Grouped thousands require a separate, explicit option:
'1,234' may instead mean a list or another locale's decimal.
"""
import argparse,json,re
from pathlib import Path
import torch
import d12a_broad_package as core
import d12a_projection_runtime as runtime

_NUM=re.compile(r'[0-9]+(?:,[0-9]+)*')
_PLAIN=re.compile(r'(?:0|[1-9][0-9]{0,5})')
_GROUP=re.compile(r'[1-9][0-9]{0,2},[0-9]{3}')
_HAZARDS=(
    ('unsupported character',r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f_]|<\s*n\s*>'),
    ('percent is not an integer literal',r'%|\b(?:percent(?:age)?s?|per\s+cent)\b'),
    ('decimal or malformed punctuation',r'\.\d|\d\s+\.\s*\d|\d[.,]{2,}\s*\d|\d\s+,\d'),
    ('signed or symbolic quantity',r'[+\-]\s*[($]*\s*\d|\$\s*[+-]\s*\d|\(\s*\$\s*\d+\s*\)'),
    ('compound quantity',r'\d\s*[:/*^=]\s*[$(]?\s*\d|\d\s+[0-9]'),
    ('attached identifier',r'[A-Za-z]\d|\d[A-Za-z]'),
)
def normalize(text,*,grouped_thousands=False):
    if type(grouped_thousands) is not bool:raise ValueError('explicit grouping policy required')
    if type(text) is not str or not 1<=len(text)<=2048:raise ValueError('prompt length')
    text=text.replace('’',"'")
    if not text.isascii():raise ValueError('non-ASCII input')
    # Do not interpret encoded markup as plain visible numbers or signs.
    if re.search(r'&\s*(?:#|[A-Za-z][A-Za-z0-9]*\s*;)|#\s*\d',text):
        raise ValueError('encoded markup or numeric identifier')
    # The supported front end is ordinary prose, not infix math. Scan
    # structural separators even when one or both literals have wrappers.
    if re.search(r'[+/*^=<>|~\x60\\]|[\[\]{}]',text):
        raise ValueError('symbolic expression')
    if re.search(r'-(?![A-Za-z])[^A-Za-z0-9]*\d',text):
        raise ValueError('signed expression')
    if re.search(r'\d\s*[\x27\x22]+\s*\d',text):
        raise ValueError('ambiguous digit separator')
    if re.search(r'\d[^A-Za-z0-9]*:[^A-Za-z0-9]*\d',text):
        raise ValueError('compound time or ratio')
    if re.search(r'\d\s*[xX]\s*\d',text):
        raise ValueError('symbolic multiplication')
    # Parenthesis, dollar signs and quotes can be useful in stories.
    # They cannot make two bare digits a single grouping or a clean list.
    visible=list(_NUM.finditer(text))
    for prev,nxt in zip(visible,visible[1:]):
        gap=text[prev.end():nxt.start()]
        if re.fullmatch(r'[^A-Za-z0-9]*[xXeE][^A-Za-z0-9]*',gap):
            raise ValueError('wrapped multiplication or scientific notation')
        if not re.search('[A-Za-z]',gap) and not re.fullmatch(r'[)\x27\x22 ]*[,.;!?]\s+[($\x22\x27 ]*',gap):
            raise ValueError('ambiguous neighboring literals')
    for reason,pattern in _HAZARDS:
        if re.search(pattern,text,re.I):raise ValueError(reason)
    def number(m):
        s=m[0]
        if _PLAIN.fullmatch(s):return s
        if grouped_thousands and _GROUP.fullmatch(s):return s.replace(',','')
        raise ValueError('expected unsigned integer with at most six digits')
    clean=_NUM.sub(number,text)
    tokens,values=core.parse_extended(clean)
    if tuple(map(int,re.findall(r'[0-9]+',clean)))!=values:
        raise ValueError('quantity boundary mismatch')
    return clean,(tokens,values)

def predict(models,text,*,grouped_thousands=False,domain='integer',pooling='path'):
    runtime._policy(domain,pooling)
    try:clean,_=normalize(text,grouped_thousands=grouped_thousands)
    except ValueError as e:return dict(status='abstain',reason=str(e))
    return runtime.predict(models,clean,domain=domain,pooling=pooling)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',nargs=2,action='append',metavar=('ARCHIVE','SHA256'),required=True)
    p.add_argument('--prompt',required=True)
    p.add_argument('--grouped-thousands',action='store_true')
    p.add_argument('--domain',choices=runtime.DOMAINS,default='integer')
    p.add_argument('--pooling',choices=runtime.POOLING,default='path')
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    models=[core.Virtual.from_archive(Path(path).read_bytes(),digest) for path,digest in a.model]
    print(json.dumps(predict(models,a.prompt,grouped_thousands=a.grouped_thousands,domain=a.domain,pooling=a.pooling)))

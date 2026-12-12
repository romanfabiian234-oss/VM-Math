"""Standard-library check of published numeric feature/coefficient witnesses, no model or raw prose."""
import json,math
from pathlib import Path

def verify(path=None):
 path=Path(path)if path else Path(__file__).with_name('witnesses.json');d=json.loads(path.read_text());patterns={p['id']:p for p in d['patterns']};checked=0
 for w in d['witnesses']:
  p=patterns[w['pattern']];x,y,e=p['left_features'],p['right_features'],p['target_effect_difference'];i,j=w['coefficient'];assert len(x)==len(y)==len(e)==2 and len(x[0])==len(x[1])==len(y[0])==len(y[1]);assert 0<=i<len(x[0])and 0<=j<len(e[0])==len(e[1]);value=d['residual_scale']*sum((x[s][i]-y[s][i])*e[s][j]for s in range(2));assert math.isfinite(value)and abs(value)>1e-12 and abs(value-w['relative_logit_change'])<1e-12;checked+=1
 assert checked==18
 return dict(witnesses_verified=checked,distinct_numeric_patterns=len(patterns),scope='Nonzero representative-program logit response only, not a trained forecast, class-posterior proof or language correctness.')
if __name__=='__main__':print(json.dumps(verify(),indent=2))

"""Optional lexical correction for the archived physical quantity-frame model.
Only masked time-unit tokens can be canonicalized, never raw quantities. This is
not a grammar guarantee: elliptic ordinals and durations may be ambiguous. Keep
disabled for reproducing the original results. No changes to model state."""
import d12xa_units_public as U
END=U.PUNCT|set('and or for to in of when if from with during but by after before until at while then per on as that so is was are were'.split())
ARTICLE={'a','an','the'}
def canonicalize(t):
    if not isinstance(t,tuple):raise TypeError('expected masked token tuple from strict frontend')
    changed=list(t)
    for i,w in enumerate(t):
        if w!='second' or not i:continue
        prev=t[i-1];nxt=t[i+1]if i+1<len(t)else None
        if prev not in ('per','every','each','<n>','a'):continue
        if nxt is None or nxt in END or (nxt in ARTICLE and prev!='a'):
            changed[i]='seconds'
    return tuple(changed)
def frames(t):return U.extract(canonicalize(t))
def predict_text(models,text):
    """Original strict public frontend and frozen weights; return (plan, answer) or None."""
    try:_,(t,ns)=U.normalize(text)
    except ValueError:return None
    return next(U.predict_arms(models,[(canonicalize(t),ns)]))['bound']
def checks():
    durations=['$ <n> per second .','<n> gallons every second ,','<n> liters each second for <n> seconds .',
       '<n> meters a second for <n> seconds .','<n> second of work .','<n> second .',
       'each second a meter records <n> pulses .','for <n> second a lamp glows .',
       'every second the skier travels <n> meters .','<n> grains per second an alarm sounds .']
    ordinal=['the second box contains <n> toys .','he paid $ <n> for a second ticket .','<n> clients each second day .',
       'she can do <n> laps every second week .','he had a second chance .','a second prize was <n> .',
       'a second hand watch costs <n> .','he sold a second - hand lamp for <n> dollars .','the second is <n> .']
    for s in durations:
        t=tuple(s.split());f=frames(t)[0][0]
        assert f.num=='second'or f.denom=='second',(s,f)
    for s in ordinal:
        t=tuple(s.split());assert canonicalize(t)==t and U.extract(t)==frames(t)
    for s in durations+ordinal:
        t=tuple(s.split());z=canonicalize(t)
        assert canonicalize(z)==z and t.count('<n>')==z.count('<n>')
    return len(durations),len(ordinal)
if __name__=='__main__':print(checks())

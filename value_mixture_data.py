"""Original sale/correction narratives with explicit physical role provenance."""
from itertools import product,permutations
from random import Random
import re

from value_support_data import Rect,vocabulary as base_vocabulary


FAMILIES = {
    "fit": ("frame clips","cloth wraps","amber trays","music stands","binder sleeves","ticket reels",
            "brass tags","linen rolls","desk flags","mask kits","leather strips","sketch pads"),
    "dev": ("pearl rings","acorn stamps","wheel caps","drain screens","reed baskets","map folders","glass rods"),
    "transfer_event": ("bus tokens","museum cards","art frames","bead kits","net hooks","birch bowls","jute sacks"),
    "transfer_roles": ("linen quilts","rope loops","wire pins","poplar planks","birch rods","view trays","cloth bands"),
}
EXTRA=("the register listed a heap counted as all from elsewhere labels handling charges "
       "freight crate package batch shipment counter studio auction hall workshop stall harbor "
       "cleared exact combined posted ledger estimate trial actual draft closed sampler planned "
       "insert old planned quote refund reference forecast sticker offered reviewed other "
       "confirmed dispatch charged sale delivery revised preliminary standing purchased realized "
       "items collected agreed separate order combined entered per originally projected "
       "mark canceled adjusted accepted submitted donated published yesterday today docket "
       "proposal before after now instead appeared records corrected was not counted "
       "also store floor note unconnected stock sold paid brought about made but prior price "
       "question final total incomplete unavailable omitted receipt without still oldest extra "
       "formerly value tag package check fully rest is unit newest quote occurred finished")
ROLE_KEYS=("C","A","B","R")


def vocabulary():
    m=base_vocabulary()
    for t in sorted(set(EXTRA.split())):
        if t not in m:m[t]=len(m)
    return m


def render(seed,i,f):
    """Returns one genuine sale and one invalid revision per shared group."""
    r=Random(809711+seed*1571+i*39953+list(FAMILIES).index(f)*48217)
    a,b=r.sample(FAMILIES[f],2)
    g=list(FAMILIES).index(f);start=2+12*g
    x,y=r.randrange(start,start+10),r.randrange(start,start+10)
    c=x+y;p,q=r.sample(range(6,148),2);rec=p*x+q*y
    type_id=i%4
    scene=r.choice(("counter","studio","auction","hall","workshop","stall","harbor"))
    cash=lambda n:f"{n} cents" if (i+g)%3 else f"${n//100}.{n%100:02}"
    stock={"C":str(c),"A":cash(p),"B":cash(q),"R":cash(rec),
           "K":str(c),"P":cash(p),"Q":cash(q),"T":cash(rec)}
    # All alternatives are deliberately wrong PHYSICAL spans, one per role.
    # Types are the same in every pair, irrespective of lexical organization.
    stems=[
        f"The {scene} sold @C items, all {a} or {b}. Each {a} cost @A, and each {b} cost @B. They took @R from that sale.",
        f"At the {scene}, {b} sold for @B each; {a} sold for @A each. The register showed @R for @C purchased items.",
        f"The receipt came to @R before any freight. It covered @C items, with {a} at @A apiece and {b} at @B apiece.",
        f"The buyer paid @R for a batch of @C. The {scene} charged @A per {a} and @B per {b}, with nothing else on the order.",
        f"Of the @C pieces dispatched on this ticket, each {a} brought @A and each {b} brought @B. A net of @R was collected.",
        f"A complete ticket for the order lists @A per {a}, @B per {b}, and @R paid. In all, there were @C pieces.",
    ]
    notes=[
        f"A different trial invoice listed @K units with the same category names, @P and @Q as tentative prices and @T not collected.",
        f"The office also found an old quote: @K items, rates @P and @Q, and a projected @T. That quote was canceled.",
        f"An unsigned estimate puts payments at @T for @K units priced @P and @Q. It is not the completed order.",
        f"An example docket shows prices @P and @Q, and @K pieces adding up to @T. This printed example was not a purchase.",
        f"The placeholder numbers for another run were @K pieces and @T expected; its tags read @P and @Q. They do not apply here.",
        f"A closed separate batch had @K items, prices @Q for {b} and @P for {a}, and earnings of @T. Only the new purchase counts here."
    ]
    core=stems[type_id] if f in ("fit","dev") else stems[4+type_id%2]
    noise=notes[(i+1)%4] if f in ("fit","dev") else notes[4+(i//2)%2]
    if f=="transfer_roles":
        query=f"What were the actual quantities of {a} and {b} on the accepted ticket?"
    else:
        query=f"How many {a} and {b} were bought on this order?"
    base=(core,noise) if i%2 else (noise,core)
    if i%5==0:base=(query,*base)
    else:base=(*base,query)
    template=" ".join(base)
    def emit(negative):
        missing="CARB"[i%4] if negative else ""
        parts=[];spans={};j=0
        for m in re.finditer(r"@[CABRKPQT]",template):
            parts.append(template[j:m.start()]);k=m[0][1]
            t=("not published","awaiting confirmation","unavailable","not entered")[(i//4)%4] if k==missing else stock[k]
            n=sum(map(len,parts));parts.append(t)
            if k!=missing:spans[k]=(n,n+len(t))
            j=m.end()
        txt="".join(parts)+template[j:]
        options=[]
        for combo in product(*[tuple(x for x in (k,d) if x in spans) for k,d in zip("CABR","KPQT")]):
            options.append(tuple(spans[z] for z in combo))
        gold=None if missing else tuple(spans[k] for k in ROLE_KEYS)
        return Rect(txt,(a,b),tuple(options),gold,(c,p,q,rec) if gold else None,
                    (x,y) if gold else None,f,f"{f}-{i}-{int(negative)}")
    return emit(False),emit(True)


def fit_set(r,x,n,ends,mode,seed,step,item,width):
    """Same number of sampled negative rows; role perturbations only in hard arm."""
    t=Random(seed*937+step*2411+item*199)
    base=[q for q in r.rows if q!=r.gold]
    t.shuffle(base)
    if mode=="mixed_hard":
        count=[j for j in n if x[j]==1];money=[j for j in n if x[j]==2]
        typed=[tuple(ends[j] for j in (ic,*a)) for ic,a in product(count,permutations(money,3))]
        # Uniform physical-order sampling over unpruned role assignments. No
        # arithmetic answer oracle, and exact original rows remain included.
        different=list(set(typed)-set(base)-({r.gold} if r.gold else set()))
        different.sort();t.shuffle(different)
        used=different[:width//2];base=used+base
    arr=base[:width-(r.gold is not None)]
    if r.gold:arr.append(r.gold)
    t.shuffle(arr)
    return arr

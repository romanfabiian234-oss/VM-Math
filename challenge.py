"""Fresh challenge set written after v0 was frozen; never used for fitting."""
import json
from pathlib import Path
from tasks import oracle
from vmmath import START, solve

# The operations in the key are independent of the model's predicted trace.
PANEL = [
    ("Start with 27; make the value 5 smaller; work out the ratio with the result below 11", [1,5], [5,11]),
    ("Start at 4; decrease 15 by the value; take one 3rd of the result", [2,4], [15,3]),
    ("Start with -3; add a further -8 to the total; use 7 as the numerator over the total", [0,5], [-8,7]),
    ("Start at 32; remove 13 from the tally; multiply the remainder by -4", [1,3], [13,-4]),
    ("Start with -5; take 3 minus the current result; find the result per 8", [2,4], [3,8]),
    ("Start at 18; add the signed adjustment -25; take the product with 9", [0,3], [-25,9]),
    ("Start with 14; use the value as denominator underneath 8; add -2 to that", [5,0], [8,-2]),
    ("Start with 7; put 15 over the current number in a ratio; subtract 3 from that", [5,1], [15,3]),
    ("Start at 31; subtract the result from 7; scale by the multiplier -5", [2,3], [7,-5]),
    ("Start with 9; add -4 onto the balance; then divide the balance by 11", [0,4], [-4,11]),
    ("Start at 22; split the value into 7 equal shares and choose one; remove -9 from that", [4,1], [7,-9]),
    ("Start at -12; compute 5 minus the present value; then multiply the answer by 3", [2,3], [5,3]),
]
FREE_FORM = [
    ("A jar had 42 marbles. Eleven went missing and 9 were returned. How many are there now?", "40"),
    ("Solve 3x - 5 = 22 for x.", "9"),
    ("What is the least common multiple of 18 and 42?", "126"),
    ("What is the sum of all integers from 1 to 20 inclusive?", "210"),
    ("A fair coin is flipped three times. What is the probability of exactly two heads?", "3/8"),
    ("A square has perimeter 60 cm. What is its area in square centimeters?", "225"),
    ("Give the remainder when 2 to the tenth power is divided by 7.", "2"),
    ("What is the positive root of x^2 - 81 = 0?", "9"),
    ("One item costs 80 dollars before a 15 percent discount. Give the discounted price.", "68"),
    ("What is the exact value of 1/6 + 3/4?", "11/12"),
    ("A worker takes 3 hours and another takes 6 hours for the same job. How many hours together?", "2"),
    ("The sequence is 4, 12, 36, 108. Give the next term under the geometric rule.", "324"),
]


def run():
    weights=Path("checkpoints/recurrent.npz")
    out=[]
    for t,labels,vals in PANEL+[(t,None,answer) for t,answer in FREE_FORM]:
        if labels is not None:
            initial=int(START.fullmatch(t.split(";")[0])[1])
            answer=str(oracle(initial,labels,vals))
            kind="new_words_structured"
        else:
            answer=vals
            kind="natural_question"
        try:
            r=solve(t,weights)
            out.append({"kind":kind,"prompt":t,"expected":answer,**r,
                        "correct":r["answer"]==answer,"returned_answer":True})
        except (ValueError, ZeroDivisionError) as e:
            out.append({"kind":kind,"prompt":t,"expected":answer,"error":str(e),
                        "correct":False,"returned_answer":False})
    Path("reports/challenge.json").write_text(json.dumps(out,indent=2)+"\n")
    for kind in ("new_words_structured","natural_question"):
        d=[x for x in out if x["kind"]==kind]
        print(kind,len(d),sum(x["correct"] for x in d),sum(x["returned_answer"] for x in d),
              sum(not x["correct"] and min(x.get("confidence",[0]))>=.9 for x in d))


if __name__=="__main__": run()

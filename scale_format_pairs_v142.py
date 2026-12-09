"""Fixed counterfactual instruction families. Held rows are authored before fitting."""
TRAINS=(
 ("Write the share as {yes}, not {no}.", "format"),
 ("Return {yes} rather than {no}.", "format"),
 ("Use {yes} instead of {no}.", "format"),
 ("Do not use {no}; give {yes}.", "format"),
 ("I do not want {no}. Report {yes}.", "format"),
 ("{yes} is required; {no} is forbidden.", "format"),
 ("{no} is wrong here. Use {yes}.", "format"),
 ("First note {no} as an option, then present {yes} only.", "format"),
 ("Please use {yes}.", "single"),
 ("Respond with {yes} only.", "single"),
 ("The output should be {yes}.", "single"),
 ("The answer is requested in {yes}.", "single"),
)
HOLD=(
 "Do I get {no} in the answer? No. I need {yes}.",
 "If the form offers {no}, bypass it and choose {yes}.",
 "Ignore {no}; I am asking you to report {yes}.",
 "I am not asking for {no}, I need {yes}.",
 "The answer box takes {yes}; do not fill it with {no}.",
 "It is essential to keep {yes} and avoid {no} at the end.",
 "Give me {yes}; the rejected alternative is {no}.",
 "May I have {yes}? Omit {no}.",
)
HARD=(
 "The chart shows {yes}, but not the needed result. Present the result as {no}.",
 "Suppose someone gives you {yes}. Correct that by expressing it in {no}.",
 "When checking your response, reject {yes}. The final answer must be {no}.",
 "Although {yes} appears in the discussion, enter the result in {no}.",
)
FORMS=(('a fraction','a percentage'),('a decimal ratio','percent notation'),
       ('a fraction of one','a value from zero to one hundred'))
TESTFORMS=(('a decimal','a percent'),('a ratio','a percentage'),
           ('a value between zero and one','a number on the zero to one hundred scale'))
LEADS=("17 of the 40 items met the target. ", "The share was 9 out of 60. ",
       "A report quotes a 20% threshold; 35 of 80 observations met it. ")
CHECK=("In the orchard, one out of four saplings bloomed. ",
       "Seventeen of the 68 survey responses backed the change. ",
       "The budget includes a 10 percent reserve, but 39 of 156 units are relevant. ")
def rows(split):
    items=[]
    if split=='fit':
        for a in LEADS:
            for yes,no in FORMS:
                for f,kind in TRAINS:
                    items.extend([(a+f.format(yes=yes,no=no),0,kind),(a+f.format(yes=no,no=yes),1,kind)])
    else:
        for a in CHECK:
            for yes,no in TESTFORMS:
                for f in HOLD:
                    items.extend([(a+f.format(yes=yes,no=no),0,'contrast'),(a+f.format(yes=no,no=yes),1,'contrast')])
                for f in HARD:
                    items.extend([(a+f.format(yes=yes,no=no),1,'hard'),(a+f.format(yes=no,no=yes),0,'hard')])
    return items

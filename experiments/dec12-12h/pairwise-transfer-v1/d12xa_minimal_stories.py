"""Authored TRAIN minimal contrasts, not mined from any benchmark.
Two visible integer literals, alternative phrase(s) in braces change the target.
All rows tagged in slot order (x0,x1). Templates are not held-out evaluation.
"""
import re

SOURCE = """
difference | x0+(x0+x1) | x0+(x0-x1) | Nell hung 18 paper cranes. Ray hung 6 {more|fewer} than Nell. How many cranes did they hang in all?
difference | x0+(x0-x1) | x0+(x0+x1) | Mina's set contains 42 cards, which is 9 {more|fewer} than Toni's set. Find the combined size of the sets.
difference | x1+(x1+x0) | x1+(x1-x0) | The west lot has 7 {more|fewer} empty stalls than the east lot. The east lot has 31 open stalls. How many stalls are open altogether?
difference | x1+(x1-x0) | x1+(x1+x0) | Wren finished 4 {fewer|more} edits than Kai did. After Kai completed 19 edits, what was their joint count?
orientation | x0+(x0+x1) | x0+(x0-x1) | With 61 seed packets in the shed, {the barn holds 7 more than the shed|the shed holds 7 more than the barn}. How many are there across both buildings?
orientation | x0+(x0-x1) | x0+(x0+x1) | Sol owns 30 badges. {I have 8 fewer than Sol|Sol has 8 fewer than me}. How many do we own together?
orientation | x1+(x1-x0) | x1+(x1+x0) | {I received 12 more letters than Pat|Pat received 12 more letters than me}. I received 40 letters. How many letters did we receive?
orientation | x1+(x1+x0) | x1+(x1-x0) | {Bess ran 9 miles farther than Leo|Leo ran 9 miles farther than Bess}. Leo ran 27 miles. Add their distances.
ratio | x0+x0*x1 | x0+x0/x1 | Otis packed 36 kits. {Ava packed 3 times as many as Otis|Otis packed 3 times as many as Ava}. How many kits did both pack?
ratio | x1+x1*x0 | x1+x1/x0 | {Rae picked 5 times as much fruit as Eli|Eli picked 5 times as much fruit as Rae}. Eli picked 45 pounds. How many pounds did they pick in total?
ratio | x0*x1-x0 | x0-x0/x1 | Bay saved 72 dollars. {Cal saved 4 times as much as Bay|Bay saved 4 times as much as Cal}. What was the difference between their savings?
ratio | x1*x0-x1 | x1-x1/x0 | The larger spool holds 6 times the length of the smaller. The {smaller|larger} spool holds 54 meters. How many more meters are on the larger spool?
ask | x0+x0*x1 | x0*x1-x0 | A robin found 11 worms and a crow found 3 times that many. {How many worms did both birds find|How many more worms did the crow find than the robin}?
ask | x1+x1*x0 | x1*x0-x1 | My cousin owns 8 times as many postcards as I do. I own 15 postcards. {How many postcards do we have together|How many more postcards does my cousin own}?
ask | x0+x0/x1 | x0-x0/x1 | A full crate weighs 48 pounds, 4 times as much as an empty crate. {What is the sum of the weights of these crates|What is the difference in their weights}?
ask | x1+x1/x0 | x1-x1/x0 | One box contains 3 times as many markers as the other. The fuller box contains 27 markers. {How many markers in all|How many more markers are in the fuller box}?
scope | (x0+x1)*2 | x0*2+x1 | Tess had 26 gems. {She earned 8 more, then doubled her collection|She doubled her collection, then earned 8 more}. How many gems does she have?
scope | (x0-x1)*2 | x0*2-x1 | A shop started with 51 glass bottles. {After sending out 6 bottles it doubled the remaining stock|It doubled its stock before sending out 6 bottles}. How many bottles remain?
scope | (x0+x1)/2 | x0/2+x1 | An editor was assigned 40 pages. {She took on 8 more and then shared all the work equally with one colleague|She gave half the pages away and then took on 8 more}. How many pages does she have now?
scope | (x0-x1)/2 | x0/2-x1 | There were 64 tickets. {After 12 were returned, half the remaining tickets were voided|Half were voided before 12 other tickets were returned}. How many tickets are still active?
goal | x0+x0+x1 | x0+x1+x1 | The outbound path to camp is 12 kilometers long and the alternate path is 7 kilometers long. I used both once and then repeated the {outbound|alternate} path. How far did I walk?
goal | x0-x1-x1 | x0-(x0-x1) | Of 52 sheets, I reserved 11 for tomorrow. Today I used {the same number as I reserved|every sheet except those I reserved}. How many sheets are still unused?
goal | x1-x0-x0 | x0+x0+x1 | A cabin is 6 miles from town. {From my 29 mile range, how many miles remain after driving to town and back|I drove 29 miles before a trip to town and back from the cabin. How far did I drive altogether}?
goal | x0*x1+x0 | x0*x1+x1 | A theater has 24 rows with 13 chairs each. {One chair is added to every row|One more complete row is added}. How many chairs are there now?
attachment | x0+x1+x1 | x0+x0+x1 | We placed 8 bowls and 17 cups on the first shelf. On the second we repeated only the {cups|bowls}, in the same quantity. How many pieces are on both shelves?
attachment | x0*3+x1 | x0+x1*3 | Initially there were 10 paintings and 16 prints. We tripled the number of {paintings|prints} without changing the other count. What is the final total?
attachment | x0/2+x1 | x0+x1/2 | We stocked 36 jars and 18 cans, but half the {jars|cans} broke. How many intact containers remain?
attachment | x0/4+x1 | x0+x1/4 | A florist kept 60 roses and 40 lilies. Only a quarter of the {roses|lilies} survived, along with all of the other variety. How many flowers survived in all?
written | x0*2+x1 | x0*3+x1 | Each rack stores 13 helmets. There are {two|three} full racks and 5 loose helmets. How many helmets are there?
written | x1*4-x0 | x1*3-x0 | An artist sold 8 tiles from a fresh batch of {four|three} trays holding 15 tiles each. How many tiles remain?
written | x0*(x1*2) | x0*(x1*4) | Each of 6 skaters paid 11 dollars for each of {two|four} classes. What was the total paid by the group?
written | x0+x1*4 | x0+x1*2 | Our library added 21 single books and {four|two} crates of 14 books apiece. How many books did it add?
divide | x0/2-x1 | x0/4-x1 | Lin put aside 80 tokens and kept {half|one quarter} for personal use. She spent 9 personal tokens. How many personal tokens were left?
divide | (x0+x1)/2 | (x0+x1)/3 | We combined 18 plum rolls and 12 apple rolls and split them evenly between {two|three} tables. How many rolls went on each table?
divide | (x0-x1)/3 | (x0-x1)/4 | Volunteers served 84 meals. Apart from 12 special meals, the rest went equally to {three|four} rooms. How many meals did each room receive?
divide | x0/x1/2 | x0/x1/4 | A batch of 96 labels is divided into 6 equal packets. A student keeps {half|a quarter} of one packet. How many labels does the student keep?
calendar | x0*x1*7 | x0*x1*12 | I save 13 dollars each {day|month}. How many dollars do I save over 4 {weeks|years}?
calendar | x0*7-x1 | x0*12-x1 | A clinic orders 15 samples every {day|month}. If 11 samples are discarded over a {week|year}, how many usable samples are left from that period?
calendar | x0*x1*60 | x0*x1/60 | A motor turns 180 times per {minute|hour}. How many turns will it make in 4 {hours|minutes}?
calendar | x0*60+x1 | x0*60-x1 | A recording lasts 17 minutes. A second recording lasts 22 seconds {longer|less}. What is the duration of the second recording in seconds?
scale | x0*2+x1 | x0/2+x1 | An invoice lists 28 dollars for service. The parts cost {twice|half} that amount plus 6 dollars. How much did the parts cost?
scale | x1*2-x0 | x1/2-x0 | Mia is 3 years younger than {twice|half} the age of her cousin. The cousin is 32. How old is Mia?
scale | x0*3-x1 | x0/3-x1 | My sister has 54 coins. I have 5 fewer than {three times|one third of} her coin count. How many coins do I have?
scale | (x0+x1)*2 | (x0+x1)/2 | A baker sold 34 muffins on Monday and 16 on Tuesday. Wednesday's sales were {twice|half} the combined count. How many muffins sold on Wednesday?
collision | (x0-x1)*2 | (x0-x1)*3 | I drew 19 maps and discarded 2. Each remaining map was copied {twice|three times}. How many copies were made, excluding originals?
collision | x0+2*x1 | x0+3*x1 | Ira has 2 points more than {twice|three times} Gil's total of 15 points. How many points does Ira have?
collision | (x0+x1)/2 | (x0+x1)/4 | I mixed 32 green beads and 4 purple beads. I then put {half|a quarter} of the mixture in a box. How many beads went in the box?
collision | x0*3-x1 | x0*2-x1 | Nell filled {three|two} bins with 16 puzzles per bin. She donated 3 puzzles. How many remain?
"""
def stories():
    out=[]
    def form(s,i):
        return re.sub(r'\{([^{}]+)\}',lambda m:m[1].split('|')[i],s)
    for line in SOURCE.strip().splitlines():
        name,left,right,s=line.split(' | ')
        out.append((name,((left,form(s,0)),(right,form(s,1)))))
    return out

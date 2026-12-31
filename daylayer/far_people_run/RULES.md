# The far-people run: rules, written before the run (31 December 2026, 13:20)
**Goal it serves:** people on foot, 100 km/h, in time in 90 of 100 drives. Now 84 with the mix of four ([result](../night_run/RESULT.md)); the woman in winter 55 and the man with a dog 58.
**Why they are missed (looked at first):** at 97 to 120 m they are 17 to 22 points tall, and in winter their hottest spot stands out by 95 to 110 grey steps instead of 150 to 200. Teaching pictures: 7 % of the Ulm people, 29 % of the RWTH people and 16 % of the ZUT people are 15 to 25 points tall. The larger detector is the weakest on the woman (0.25 at 110 m, the old one 0.56); the old one learned from FLIR pictures, the larger one did not.
**Theory:** if these two recordings came up to the others (about 95), the mean would go from 84 to about 91. So more than 3 points are possible.
**The lesson, one round:** all Ulm nights once (5,363), RWTH (2,667), ZUT (471), the FLIR teaching pictures in which every person is warmer than what is beside him (day pictures with cold people are left out), and 6,000 far pictures: four or nine real pictures shrunk to a half or a third and laid side by side, chosen so that people come out 12 to 28 points tall; in 4 of 10 the people are made fainter (contrast 0.4 to 0.8). People who come out smaller than 10 points are painted over. Less random shrinking than before (0.75 to 1.25), so that small stays small.
- **`far1`:** the larger detector, goes on from `med1`, 10 rounds. **`fars`:** the small one, goes on from `all2`, 10 rounds. Last round counts.
- No LYNRED picture teaches.
**Exam:** the 6 night recordings with people on foot (known, they led to this lesson, so this is development) and the 8 night rides (used once). Limits from the 1,889 night traffic pictures. The mix is fixed: `six` = old, `all` 1, `all` 2, `med1`, `far1`, `fars`, equal weight.
**Marks (dry, 1 false find in 100 pictures):**
1. `six` on foot at 100 km/h at least 3 points above `four` (84).
2. Woman in winter and man with a dog each at least 10 points above `four`.
3. Night rides: mean not more than 2 points below `four` (93), no ride more than 5 below.
4. Goal 90 on foot.
**Extra, no marks:** the finished detectors with a larger input (1,280 instead of 960 points), and people in the night traffic pictures found by height.
**Weak points:** few people in the exam. A shrunk picture is cleaner than a real far one. The strongest "false finds" of the limit may be people without a label; Dileep looks at them separately, and that changes nothing in these marks.

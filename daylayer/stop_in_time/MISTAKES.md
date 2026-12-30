# What does it take for a person? (30 December 2026)

Sharp heat camera in night traffic, 1,889 pictures of 4 drives (LYNRED, private, only numbers here), the frozen old detector. 2,331 people it found (not hidden) against 185 mistakes (from strength 0.2, about 1 in 10 pictures). [Code](mistakes.py).

**Eleven measures of a person** from the raw heat values: shape, warmth against the strips beside it, head, shoulders, feet on the road and so on. Limits = the middle 95 % of the people.

| Measure | Limits of real people | Typical person | Typical mistake | Mistakes inside the limits |
|---|---|---|---|---|
| Width / height | 0.29 to 0.67 | 0.44 | 0.50 | 81 % |
| Feet on the road (error, share of the height) | -0.81 to 0.77 | -0.02 | -0.10 | 83 % |
| Hottest spot against beside it (raw units) | 375 to 2,950 | 937 | 693 | 86 % |
| Top narrower than body | 0.08 to 3.9 | 0.53 | 0.40 | 90 % |
| Head warm | -0.20 to 1.04 | 0.51 | 0.33 | 91 % |
| Warm share of the box | 0.08 to 0.45 | 0.22 | 0.22 | 93 % |
| Evenly warm | -0.24 to 0.77 | 0.46 | 0.47 | 94 % |
| Free on both sides | -0.57 to 0.72 | 0.33 | 0.28 | 94 % |
| Warm from top to bottom | 0.28 to 1.00 | 0.75 | 0.72 | 94 % |
| Busy surroundings | 0.02 to 0.93 | 0.27 | 0.31 | 95 % |
| Body warmer than beside it (raw units) | -136 to 1,428 | 424 | 308 | 96 % |

**All eleven at once:** 44 % of the mistakes pass every limit. The limits would throw out 56 % of the mistakes, but also 31 % of the real people.
**Weighing all measures together** (made on three drives, counted on the fourth): no gain. 1 false in 10: 85 % of the found people kept, before 85. 1 in 100: 46 %, before 63. Stop in time at 100 km/h: 7 instead of 58 (strict), 86 instead of 95 (loose). **Not taken.** The best single one, width / height, gives 2 points (65 against 63, 87 against 85), picked afterwards.

## Where the mistakes sit
68 where nothing is labelled (typically 19 points tall), 57 beside or behind a marked person, 53 on cars, 7 on trains, trucks and animals.
**Are they people nobody marked? No.** The normal camera's labels of the same moment confirm 96 % of the known people, but only 5 % of the mistakes (6 % by luck).
On the Berlin drives (coarser camera) it is different: of the 60 strongest "mistakes" about half look like real people without a label, at least 7 are roadside posts, the rest cannot be told. Looked at once by eye, so rough.

## What this means
One heat picture alone does not hold the difference at this size. A second, independent look has to decide. The normal camera is the strongest candidate: its human-made labels separate the two almost completely (95 % of the small people against 5 %). That is the upper limit, not what a detector reaches on a dark road.

## A correction
The false finds in [RESULT.md](RESULT.md) were counted with a lens of about 790 picture points, the people with one of 1,200. I had written "the same kind of camera". So the limits "1 in 100" and "1 in 10" are not exactly those of the sharp camera, and the `present` one is off more. The order of the results should hold, the exact numbers are uncertain.

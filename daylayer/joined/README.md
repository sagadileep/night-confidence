# Everything joined: thermal camera, normal camera, radar, memory (25 December 2026)

**Question:** does everything together find more people than the best part alone, at the same number of false alarms? **Yes, in this test: 86 % instead of 81 %.** Rules, fixed before each step, and every change: [RULES.md](RULES.md). Film: [Night_Confidence_Joined.mp4](../../Night_Confidence_Joined.mp4)

Ten night drives (DSERT-RoLL), people up to 60 m, 1 false alarm in 10 pictures for every row.

| People inside the thermal picture | Rain (45) | Dry (297) | All (342) |
|---|---|---|---|
| Normal camera alone | 0 % | 48 % | 42 % |
| Old thermal detector | 7 % | 82 % | 72 % |
| Rain thermal detector | 78 % | 60 % | 62 % |
| Both thermal detectors (best until now) | 73 % | 82 % | 81 % |
| **Everything joined** | **80 %** | **87 %** | **86 %** |

In the wider picture of the normal camera (351 people): joined 83 %, both thermal detectors 79 %.

## What each part brings (342 people)
| | Rain | Dry | All |
|---|---|---|---|
| Joined | 80 % | 87 % | 86 % |
| without radar | 67 % | 86 % | 83 % |
| without memory | 76 % | 85 % | 83 % |
| without the normal camera | 78 % | 89 % | 87 % |

Radar and memory help. **The normal camera brought nothing here** (the difference is 5 people, within chance). It stays, because the driver sees its picture.

## Memory beside the car
In 35 moments (9 people) a person is outside the thermal picture, in 25 of them outside both cameras.

| | First version | Repaired version |
|---|---|---|
| Right place (within 2 m) | 24 of 35 | 20 of 35 |
| Outside both cameras | 17 of 25 | 14 of 25 |
| Kept place without a labelled person, in 449 pictures | 246 | **61** |

The repair joins copies of one person and forgets a place that the thermal camera sees empty. It was made after seeing the first result on the same drives, so it is not an independent exam.

## An error in our own earlier tests
35 of the 377 people in our earlier counts were not in the thermal picture at all, 25 of them in no camera picture. They were counted as missed. The earlier numbers of all detectors on these ten drives were therefore too low. The table above replaces them. The order of the detectors stays the same.

## Read with care
- The gain of 4.7 points could be between about 0 and 12 by chance (drives drawn again, 90 % range -0.5 to 11.8).
- Only three rain drives with 45 labelled moments. 80 against 73 % in rain are three moments.
- Moments, not different people. These drives were used in earlier tests. New drives are needed for proof.
- Every drive was judged by weights learned on the other nine. The laser is not used by the system. The car's own movement comes from the dataset.
- Some remaining false alarms look like real people without a label. They were not removed.
- Calculated afterwards, not live.

## Files
`joined.py` system and tests A and B, `memory.py` temporary memory, `beside.py` test C, `film.py` film. `results/first_test.json` is the very first result, before the error was found.

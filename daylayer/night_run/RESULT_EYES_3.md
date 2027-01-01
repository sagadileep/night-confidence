# Third eye test: passed, and what it does to our numbers (1 January 2027)
Rules, written before he looked: [RULES_EYES_3.md](RULES_EYES_3.md). Count: `eyes/count_eyes3.py`. Judge: Dileep, 134 places in mixed order.

| Hidden kind | places | person | not | unsure | needed |
|---|---|---|---|---|---|
| people who have a label | 15 | **15** | 0 | 0 | at least 12 |
| empty warm spots | 20 | **0** | 16 | 4 | at most 2 |
| strongest "false finds" of our detectors | 99 | **77** | 14 | 8 | |

**Passed.** So 77 of the 99 strongest "false finds" count as people or cyclists without a label (in 68 pictures, all 4 night drives). Where he said no, it was mostly car antennas and traffic lights, he says. By the rules the 77 are taken out for all versions alike; unclear and unseen ones stay false; the limits (1 false find in 100 pictures) are set again.

**In time in ... of 100 drives, strict limit:**

| | on foot, labels as they came | on foot, after the eye test | 8 night rides, labels as they came | 8 night rides, after the eye test |
|---|---|---|---|---|
| **100 km/h** | | | | |
| old detector | 59 | 79 | 87 | 99 |
| mix of four (960 points) | 84 | 99 | 93 | 99 |
| `three` (old, all2, med1 at 1,280 points) | 94 | **100** (99.7) | 94 | **100** (99.6) |
| **120 km/h** | | | | |
| old detector | 2 | 9 | 0 | 4 |
| mix of four | 9 | 36 | 1 | 16 |
| `three` | 24 | **49** | 6 | **48** |

Weakest single recording of `three` at 100 km/h after the eye test: 96.7 (slow cyclist in the country). At 120 km/h the two town recordings on foot end at 120 and 130 m, too short to pass at all; the other four have 48 to 85.

The goal (90 at 100 km/h) is reached by `three` in both exams, also with the labels as they came (94 and 94).

**What weakens this**
- The judge is the maker of the project. The empty spots were easier to tell than antennas and traffic lights, so some of the 77 may still be wrong. A second person should repeat the test.
- The six recordings on foot are known to us, and `three` was put together after their numbers were seen. The 8 night rides were new for the larger input. Few different people in all exams, dry weather, people upright and walking or riding, standing camera in the exam recordings.
- The limits after the eye test are set partly by finds nobody has looked at (13 of 19 for `three`), which count as false. That is the careful side.
- 1 false find in 100 pictures is still much for a real car at several pictures a second. The light asks for two finds in a row, and radar and laser come after; that whole chain has not been tested on these pictures.
- The time and the distance needed are calculated (1.5 s and 7 m/s² on a dry road, 3 looks a second), nobody has driven it.

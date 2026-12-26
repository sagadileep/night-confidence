# Second eye test: does the whole system help, and does the cue add anything? Rules, written before the first try (26 December 2026)

The [first test](RULES_EYE_TEST.md) was not decided. The scenes were known, few, and counting sevens was too much to do at once. This test is new.

**Scenes:** night drives with a normal and a heat camera from Korea ([KAIST](https://soonminhwang.github.io/rgbt-ped-detection/), sets 03, 04 and 05; campus, main road, small streets). He has never seen them in this project's live program or tests. Each scene lasts up to 3.5 s and is shown **once**.
- *With people:* taken by rule, not by taste. The heat detector sees 1 to 5 people for at least 2 s, the nearest is 30 to 140 pixels tall, and scenes start at least 3.5 s apart. Where the car stood still, only one scene per stop. Every scene was then checked by eye in the heat picture: only real people stay. Out: far crossings and rows of parked motorbikes where nobody can say what is a person.
- *Quiet:* no find at all, spread over the same drives, drawn by lot, checked by eye.

**In the end 60 scenes:** 45 with people (15 of each kind) and 15 quiet (5 of each kind, in 3 of the 5 of kind C the cue calls for nothing). Checking by eye was needed: in two scenes without a find there was a person after all, in one of them clearly missed by the detector; three more were doubtful. All five were replaced or left out. The mean difficulty of the three kinds is the same (6.79, 6.78, 6.78).

**What he does:** as the scene starts, a digit lights up in a small box below the road for 1.5 s, like a look at the speed. He reads it, then looks at the road. SPACE as soon as he sees a person **himself**. A light alone is no reason to press, it can be wrong. After the scene he types the digit.

**Three kinds, a third of the scenes each:**
- **A, eyes only:** the normal camera's picture.
- **B, clear view:** the system's clear view (brighter, shapes from the heat picture where it is black).
- **C, clear view and cue:** the same with the soft light and the ring at the most urgent person.

The scenes with people are sorted by how hard the person is to see in the normal picture (contrast to the surroundings and size), then cut into groups of three. In each group a lot decides which is A, B and C. The order is drawn by lot. Quiet scenes are shared out the same way. In some of the quiet scenes of C the cue calls at an empty place, on purpose, so that nobody can just follow the light.

**The cue here** comes from the heat detector and its tracking in the picture. These drives have no radar and no speed, so it calls as soon as a person is certain (three finds), not from a number of seconds. The webcam is not used: the cue stays until SPACE. Only people whom the system finds are in the test. How many it misses is a different question and was counted elsewhere.

**Counted:** time from the start of the scene until SPACE. Not pressed: missed, 3.5 s is used. Pressing in the first 0.25 s is not a reaction and counts as pressed for nothing.

**Two questions, fixed:**
1. *Does the system help?* C against A.
2. *Does the cue add something to the clear view?* C against B.

For each group of three the difference in time, then the mean, and all ways of swapping the signs as the check for chance. **Yes** needs: faster, chance 2.5 % or less (two questions), and not more presses for nothing in the quiet scenes than the other kind plus one. **Worse** the same way round. Otherwise **not decided**. Missed people are shown for all three kinds.

**What it cannot show:** one driver, who built the system and sees which kind is shown. A screen, not a road, and a camera that sees less than an eye in the dark. So A is probably harder than reality. Neighbouring scenes can show the same people.

# Result (26 December 2026, first round, one driver)

**By the rules: not decided, for both questions.** The first question missed it by one point, and that point matters.

| | A: eyes only | B: clear view | C: clear view and cue |
|---|---|---|---|
| Time until SPACE, mean | 1.41 s | 1.22 s | **0.93 s** |
| Middle value | 1.18 s | 0.99 s | **0.86 s** |
| Slowest scene | missed (3.5 s) | missed (3.5 s) | **1.5 s** |
| Missed people, of 15 | 1 | 1 | **0** |
| Pressed for nothing, of 5 quiet scenes | **0** | 1 | 2 |

| Question | Faster by | Chance (needed: 2.5 % or less) | Verdict |
|---|---|---|---|
| 1. Whole system (C against A) | 0.48 s | 1.4 % | fast enough and not chance, **but** 2 presses for nothing against 0. The rules allow one more. **Not decided** |
| 2. Cue on top of the clear view (C against B) | 0.29 s | 14 % | **Not decided** |

**The weak point:** in 2 of the 3 scenes where the cue called for nothing, he pressed anyway. So he partly trusts the light instead of his eyes. Then some of the speed in C can come from following the light, not from seeing. This test cannot separate the two.

**Looked at afterwards (ideas, no proof):** the gain sits mostly in the scenes where people are hard to see (0.67 s in the harder 8 groups, 0.26 s in the easier 7). Without the group with the missed person it is 0.33 s, chance 2.8 %, so the result hangs partly on one scene.

**Next:** the cue has to show why it calls, so that the driver can check it at a glance. And the next test needs many more false calls.

# The big run: result (28 December 2026)

Rules, written before the run: [RULES.md](RULES.md). All marks at one wrong find in ten pictures, on single pictures of the heat camera. **Nothing goes live.**

**A fault in the private version.** The error number of `people_french` became invalid after about 3,000 of 5,461 steps of its first round, and the detector is
badly damaged (30 % on the French test pictures). My program should have stopped there and did not. So this run says nothing about what the French pictures can teach.

| People found | Old detector | Rain detector | New, `people_open` |
|---|---|---|---|
| French test pictures, night (492 pictures) | 59.7 % | 53.1 % | **60.8 %** |
| Ten live drives, dry (322 people) | 70 % | 54 % | 70 % |
| Ten live drives, rain (55) | 7 % | **64 %** | 51 % |
| Exam drives, snow (280), never taught with snow | 38 % | 44 % | **49 %** |
| French country road at night, person at 110 to 150 m | **80 %** | 49 % | 28 % |

- **Mark 1 (French test pictures):** better by one point. **Mark 2 (crossings by distance): worse** than the old detector on the country road, so `people_open` does not replace it.
- **The old detector sees far:** on the French country road at night it finds the crossing person in every picture up to 120 m, in 88 % at 130 m, 75 % at 140 m and 38 % at 150 m. One place, one person, 16 pictures at each distance, a camera with a narrower view than ours.
- **Two detectors together, joined in a simple way, chosen on the drives:** old with new against old with rain: ten live drives 69.8 against 70.3 % (rain 42 against 60 %), snow 48 against 44 %, French test pictures 61.9 against 53.7 %, French country road at 110 to 150 m 29 against 54 %. Better in some, worse in others: not swapped.
- **Animals:** 46 of 60 set-in animals get a light (the live version 51), 43 with 1.5 s or more (46); 60 of 208 in the film from a moving car (27). Not live.

# The gentle run: result (28 December 2026, 15:00)

Rules: [RULES_GENTLE.md](RULES_GENTLE.md). Same exams, same way of counting for all, each detector at its own bar of one wrong find in ten pictures (never below 0.03). The French numbers were counted again with one new script for all detectors,
so they differ a little from the table above.

| People found, night | Old | Rain | `people2_open` | `people2_french` (private) |
|---|---|---|---|---|
| French test pictures (492 pictures, 1,474 people) | 47.7 % | 44.6 % | 50.8 % | **56.1 %** |
| Country road, 110 to 150 m | 88 % | 96 % | 66 % | **100 %** |
| Country road, 160 to 200 m | 39 % | 57 % | 11 % | **100 %** |
| Country road, 210 to 250 m | 3 % | 5 % | 0 % | **56 %** |
| Ten live drives, dry (322) | 70.2 % | 54.3 % | 71.7 % | **72.4 %** |
| Ten live drives, rain (55) | 7 % | **64 %** | 40 % | 20 % |
| Snow (280) | 37.5 % | 48.6 % | **55.0 %** | 40.7 % |

- With the higher bars of the French test pictures the private version still finds 96 %, 74 % and 9 % in the three far bands on the country road (old: 62, 9 and 0 %).
- **Read with care:** one place, one person, 16 pictures at each distance. The set's other crossings, other seasons and another person with the same camera, were used for teaching. It shows other times and people, not other cameras.
- **`people2_open` misses mark 2** (worse than the old one far away), so it does not replace it.
- **The private version** is taught on LYNRED pictures: research only, never published, never used in a vehicle.

## The public version as a third detector in the whole system

Heat detectors, normal camera, radar and memory together, the weights learned again on the ten live drives only and then frozen (`joined/third_detector.py`, the method of the [night exam](../joined/NIGHT_EXAM.md)). At one wrong find in ten pictures:

| People found | Live now (old + rain) | New instead of old | **Old, new and rain** |
|---|---|---|---|
| Ten live drives (342; the weights were learned here) | 90.4 % | 89.8 % | **92.1 %** |
| 32 night exam drives, all people in snow (223) | 70.0 % | 87.0 % | **85.7 %** |
| of these, 30 to 60 m away | 44 % | 78 % | **76 %** |

- Kept beside the old detector nothing is lost far away on the country road (88 % at 110 to 150 m, as now, without camera, radar and memory).
- With the limit fixed on the ten drives it finds 84 % instead of 65 % in the exam drives, with 4.7 instead of 2.8 wrong finds in 100 pictures.
- **Read with care:** 223 moments, but only 11 people, from one night. These drives were used before, and "old, new and rain" was not written down as a candidate before the run.
- **Still to do before it goes live:** false lights in the live program, and the speed with three heat detectors.

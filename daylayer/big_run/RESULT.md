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

# Teaching the thermal detector rain: result of run rain1 (23 December 2026)

> **Correction, 25 December 2026:** 35 of the 377 people on these ten drives are not in the thermal picture, 25 of them in no camera picture. They were counted as missed, so the percentages here are too low for every detector. Corrected numbers: [joined/README.md](../joined/README.md).

Ten night drives, 377 labelled people up to 60 m, 1 false alarm in 10 pictures for every row. Rules written before the run: [RULES.md](RULES.md).

| | Rain (55 people) | Dry (322) | All (377) | 30 to 60 m (201) |
|---|---|---|---|---|
| Old detector | 4 % | **73 %** | 63 % | 68 % |
| A: new, trained without rain (control) | 0 % | 42 % | 36 % | 21 % |
| B: new, trained with rain | **64 %** | 54 % | 55 % | 47 % |
| Old and B together | 60 % | 72 % | **71 %** | **72 %** |

- **The rule was passed:** in rain at least 30 % and more than A (64 against 0), and on dry nights not below A (54 against 42).
- **But B alone is worse than the old detector on dry nights.** That is why both are used together ([together.py](together.py)). Using them together was decided after seeing the result, not planned. The strength of each find was set on the other nine drives, never on the drive being scored.
- **Weak:** only three rain drives, all from one evening, and training rain is from the same day. The test drives are the same ten as in the first count. It needs new drives.
- Close by (under 15 m) it is still poor: 36 % together, 44 people.
- `results/rain1/B.pt` is for research only, see the last lines of the rules.

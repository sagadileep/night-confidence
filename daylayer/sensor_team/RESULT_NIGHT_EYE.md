# A zoomed camera look that knows people at night: result of the small test (30 December 2026)
[Rules and marks](RULES_NIGHT_EYE.md), written before the count. [Numbers](night_eye_result.json).

**In short: all marks missed. No big training run is started.**

565 moments of 27 people. "In doubt" are the 117 moments that the system loses at the strict limit (12 of them have no find at all).

| Camera look | People in doubt confirmed | Fooled | Whole system, strict | Snow | Dry and rain | Gain over 79.3 (90 % range) |
|---|---|---|---|---|---|---|
| None | | | 79.3 | 69.1 | 86.0 | |
| Ready-made detector, zoomed | 15 % | 2.6 % | 81.1 | 68.2 | 89.5 | -1.6 to 5.1 |
| Taught on US night pictures only | 15 % | 3.9 % | 81.6 | 70.4 | 88.9 | -1.2 to 5.0 |
| Taught on US nights and the other Korean nights | 25 % | 3.1 % | 83.5 | 74.0 | 89.8 | 0.1 to 8.0 |
| **Joined (the one the marks are for)** | **27 %** | 3.3 % | **82.8** | 73.1 | 89.2 | -0.1 to 8.4 |

| Mark | Result | |
|---|---|---|
| Confirms at least 40 % of those in doubt, fooled at most 4 % | 27 %, 3.3 % | **missed** |
| Whole system at least 84 | 82.8 | **missed** |
| Lower end of the gain above 0 | -0.1 | **missed, just** |

The best line of the table (83.5) was not the one chosen before the count, so it does not count as the result.

## What it tells us
- **Pictures from the own camera teach more than pictures from another one.** With US pictures only, 37 % of all people are kept; with the other Korean nights added 63 %.
- **One person decides a lot.** 29 of the 117 lost moments belong to one person in light snow, seen through a glaring, wet lens; the camera confirmed 1 of them. Without this person the system without zoomed look is at 83.9 instead of 79.3.
- **The better lead is time.** Of the 117 lost moments, 51 come at most 2 seconds after the system was already sure of the same person (37 within 1 second). The light goes out although the person is still there. Holding on to somebody once found could bring up to 6 points (1 second) or 9 points (2 seconds), before the price: false finds would be held longer too. 62 moments come before the person was ever sure.

## Read with care
- The last point was seen after the count. It is an idea with an upper bound, not a result.
- The ready-made look was counted again with the same way of cutting out for people and false finds: 81.1 instead of 81.4.
- 27 people, drives used many times, labels made with the help of the laser.

Night pictures for the lessons: [BDD100K](https://arxiv.org/abs/1805.04687), University of California, for research, teaching and non-profit use. Picture reader: DINOv2 small, Meta, Apache 2.0. No pictures are stored here.

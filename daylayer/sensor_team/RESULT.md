# Heat leads, radar, laser and normal camera help. Result (30 December 2026)

**The whole team finds more than the heat camera alone: 71 instead of 64 of 100 at the strict limit, 82 instead of 76 at the loose one. The goal of 90 is not reached, and the laser did not earn its place at the strict limit.** [Rules](RULES.md), written before. [All numbers](result.json). [Program](team.py).

42 night drives (dry, rain, snow), 1,700 pictures, 565 labelled moments of only 27 people, up to 60 m. Weights learned on four nights, judged on the fifth.

People found of 100, after 27 finds that are clearly real people without a label were taken out of the false finds:

| | Strict: 1 false in 100 | Loose: 1 false in 10 |
|---|---|---|
| Heat alone | 64 | 76 |
| Heat + radar | 66 | 77 |
| Heat + laser | 65 | 82 |
| Heat + normal camera | 66 | 80 |
| Heat + radar + laser | 64 | 81 |
| **All four** | **71** | **82** |

| Gain in points (90 % range, drives drawn again) | Strict | Loose |
|---|---|---|
| All four over heat alone | **+6.4** (2.4 to 12.8) | +6.0 (-0.2 to 13.5) |
| Laser added to heat + radar | -2.0 (-8.1 to 5.9) | **+4.4** (0.4 to 9.1) |

The middle values of the drawn drives lie close to these gains (6.7, 5.7, -0.3, 3.9). Without taking the 27 out: all four 69 and 81, heat alone 62 and 75.

## Marks
- **Goal, 90 at the strict limit: missed** (71). Without snow: 83 strict, 93 loose.
- **Laser, +5 at the strict limit: missed.**

## How often is each helper right on the doubtful finds?
239 people, 1,106 false finds. Theory asked for 89 % from one helper, 81 % from each of two, 76 % from each of three.

| Helper alone | Keeps people | Rejects false finds | Right |
|---|---|---|---|
| **Laser** | 78 % | 83 % | **80 %** |
| Radar | 44 % | 82 % | 63 % |
| Normal camera | 33 % | 68 % | 50 %, like a coin |

## What this tells us
- **The laser is the best helper**, but its result is flattered: the people were labelled with its help. It hits 99 % of them.
- **The theory was too friendly.** It assumed that helpers make their own mistakes. With heat, radar and laser, 10 of the 17 strongest false finds come from one drive: the edge of a car with people standing beside it. It is warm and as tall as a person.
- **The normal camera is a coin on dark people, but it knows cars.** That is why all four together win at the strict limit: it takes away most of the false finds on that car. The normal camera needs light to judge people, which is the reason for the headlight spot.
- **Snow is the weak place:** 52 strict, 66 loose, against 83 and 93 on the other nights. In snow the heat detectors never propose 30 % of the people at all (other nights 4 %). A helper cannot save someone who was never proposed.
- Other false finds: striped posts, tree trunks, parked bikes, lamp posts.

## Read with care
- 27 people are few. These drives were counted before, so this is development, not a final exam.
- Up to 60 m only. Nothing here says anything about 100 m.
- The strict limit rests on 17 false finds.
- I judged the 271 false finds by eye, without strengths, laser or system name, but alone. 22 more may be people ([list](perhaps_people.json)) and stay counted as false. In one picture the same find can belong to several versions.
- The doubtful finds are all finds below the strict limit, because there is less than one false find per picture in total.

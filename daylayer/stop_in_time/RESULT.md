# Can it stop in time at 100 km/h? Result (30 December 2026)

**Not yet. Marks 1 and 2 missed, mark 3 held.** [Rules](RULES.md), written before. [All numbers](result.json). One frozen detector, nothing taught. Source of the pictures: LYNRED Mobility Dataset (private, only numbers here).

Drives of 100 in which the light comes early enough to stop on a dry road, mean of 6 night recordings (lowest to highest recording):

| Alarm limit | Camera | 50 km/h | 80 km/h | 100 km/h | 120 km/h |
|---|---|---|---|---|---|
| **Strict: 1 false in 100 pictures** | present | 90 (61-100) | 9 (0-29) | **0** (0-1) | 0 |
| | sharp | 100 | 97 (87-100) | **58** (24-97) | 6 |
| | both | 100 | 90 (70-100) | **39** (7-86) | 1 |
| Loose: 1 false in 10 pictures | present | 100 | 78 (4-97) | 23 (0-68) | 0 |
| | sharp | 100 | 100 | 95 (89-100) | 30 |
| | both | 100 | 100 | 85 (72-100) | 19 |

## What this tells us
- **The sharp camera is the big step.** At 80 km/h from 9 to 97, at 100 km/h from 0 to 58, with the same detector.
- **At 100 km/h the person is seen, but the system is not sure enough.** With the loose limit 95 of 100, with the strict one 58. What stands between us and the goal are false finds, not blindness.
- **The simple joining is wrong.** `both` is worse than `sharp` alone, because the present camera uses up half of the allowed false finds and gives nothing back far away. Each camera should speak only for its own distance.
- **Weakest:** the woman in winter (24 at 100 km/h, sharp) and the man with a dog.
- **Wet road at 100 km/h (119 m):** 14 with the sharp camera. That needs more reach than this camera has with this detector.

## The theory was partly wrong
The page said that people of 8 points are almost never found. In busy traffic pictures, yes. For one person alone on a free road the present camera found 55 % in single looks at 100 m, with the loose limit. With the strict limit it was 3 %. The shrunk picture is also cleaner than the picture of a real coarse camera, so the present camera looks too good here, not too bad.

**Limits:** 6 recordings with few different people, standing camera, free straight road, person in full view: the best case. How long false finds stay on the screen is not measured. The false finds are counted from only 18 pictures at the strict limit, so that limit is rough.

**Correction (12:15):** the false finds come from a camera with a wider lens (about 790 picture points) than the people (1,200). The alarm limits are therefore only close to those of the sharp camera. Details: [MISTAKES.md](MISTAKES.md).

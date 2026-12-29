# People far away: our heat camera against a sharper one (29 December 2026, 20:30, written before the test)

**Question:** with animals, a sharper heat camera doubled the distance (`../animals/RULES8.md`). Is it the same for people? This time nobody is set in: real people, real nights, measured distances.

- **Pictures:** all 5,780 night moments of "Seeing Through Fog" (Ulm) with labels: clear, fog, snow. They stay on the laptop, only counts leave it.
- **Sharp camera:** the Axis heat camera as it is (640 x 480, 26 degrees, 3.1 times as sharp as ours). **Ours:** the same picture made smaller to the sharpness of our camera (439 picture points), mirrored around, as in `sharp_night.py`.
- **Detectors:** the two people detectors of the live program (`old`, `rain`), frozen, never taught on these pictures. Only the heat picture, no normal camera, no radar, no memory. One picture at a time.
- **Who counts:** class `Pedestrian`, whole box inside the heat picture, up to 130 m, by distance. Main number: people who are **not hidden** (label 0). A find counts as in `../next_car/RULES.md` (overlap 0.3, up to 1.2 degrees to the side).
- **Same strictness for both:** each camera gets its own limit, set on the learning recordings so that there is **1 false alarm in 10 pictures**. The result is counted on the other recordings. People without a label who are found count as false alarms, which hits the sharp camera harder.
- Luck check: the same finds against the labels of another picture.

**It is a yes if, on the result recordings, at 60 to 100 m**
1. the sharp camera finds at least **twice** as many people as ours, and
2. it finds there at least as many as ours finds at 30 to 50 m (twice the distance),
3. with at most **1.2** false alarms in 10 pictures.

Known before: on 25 December these detectors were counted on the sharp pictures up to 60 m (`../next_car/RESULT.md`). Beyond 60 m, and for our camera, nothing was counted.

# Result (29 December 2026, 21:30): not passed. Two of three marks reached

4,437 pictures of 547 recordings, people who are not hidden, limit from the learning recordings.

| Distance | 15-30 m | 30-50 m | 50-60 m | 60-80 m | 80-100 m | 100-130 m | **60-100 m** | False alarms in 10 pictures |
|---|---|---|---|---|---|---|---|---|
| Our camera | 55 % | 38 % | 16 % | 5 % | 0 % | 0 % | **3.5 %** (2 to 5) | 0.44 |
| Sharp camera | 48 % | 42 % | 24 % | 17 % | 4 % | 2 % | **12.5 %** (10 to 15) | 0.47 |

1. At least twice as many at 60 to 100 m: **yes**, 3.6 times (2.7 to 5.0).
2. As many as ours at 30 to 50 m (twice the distance): **no**, 12.5 against 38 %.
3. At most 1.2 false alarms in 10 pictures: **yes**.

## Why (looked at afterwards, only to explain it, `why.py`)

The limit from the clear learning nights is stricter than needed (0.45 instead of 1 false alarm in 10). With exactly 1 in 10 on the result recordings:

| | 15-30 m | 30-50 m | 60-80 m | 80-100 m | 60-100 m |
|---|---|---|---|---|---|
| Our camera | 64 % | 54 % | 17 % | 4 % | 12 % |
| Sharp camera | 59 % | 53 % | 31 % | 13 % | 25 % |
| Sharp camera, detector taught on it (25 December) | 66 % | 64 % | 35 % | 15 % | 28 % |

- The sharp camera helps far away (2 times as many), but not close up. With people the picture is not the only limit: at 60 to 80 m a person is still about 30 points tall in the sharp picture, and most are missed.
- **The people detectors are the weak part.** They were taught on other cameras and mostly on people close by. The animal detector was taught small, far animals on purpose, the people detectors never were.
- Part of the misses is the test itself: the labels come from the normal camera, which does not take its picture at the same moment.

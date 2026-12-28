# Real deer filmed from a car: how they are split (28 December 2026, 13:00, written before any detector saw them)

**Data:** "Deer" by deer-cyqbv on Roboflow, CC BY 4.0, 12,040 pictures (about 10,400 different moments), TOPDON TC001 heat camera, 256 x 192, on a car in Mars Hill, North Carolina
(Real-time Deer Detection and Warning in Connected Vehicles via Thermal Sensing and Deep Learning, arXiv 2509.18779). One neighbourhood, so it shows other days, not other places.

- **Exam:** every picture of the recording days 1969-12-31 (camera clock not set), 2025-05-21 and 2025-05-31. Never taught, never used to choose anything. The set's own split into train and test is not used: it mixes neighbouring pictures.
- **Teaching:** 2025-06-01. Its last stretch (from 21:10) is the watch part, for choosing.
- Black and white pictures only. For the exam every fifth picture, since neighbours are nearly the same.
- **First measured:** what the live version and the version of the big run find, at one wrong find in ten pictures, by size in the picture.

## Starting point (measured 28 December, 13:55, exam days, 356 pictures, 632 deer)

| | Strength 0.25 (as in the live program) | Wrong finds |
|---|---|---|
| Live version | 190 of 632 = 30 % | 21, of these 18 as bright as a deer (often deer without a name) |
| Version of the big run | 199 = 31 % | 10, all 10 as bright as a deer |

## The deer run (`daylayer/deer_run/`), marks written before it starts

6,000 steps from the version of the big run, small steps (2e-4), a calm number format, a stop if the numbers run away. About one picture in five is a real picture from the car, and the same deer, cut out, stand in our own road pictures.
The snapshots, the share of the second look and the light rules are chosen on the watch part, on `fair.py` (kept-back places and roads) and never on the exam days.

**It goes into the live program if**
1. on the exam days it finds at least **60 %** of the deer at the strength the live program will use, with no more wrong finds a picture than the live version now,
2. on the 60 set-in animals of RULES3 it has at least 51 lights and 46 with 1.5 s or more, and on the second 60 (`SEED=99`) at least 56 and 53,
3. it gives at most 2 false lights in the ten live drives and at most 5 in the KAIST drives, as the live version.

**Limit:** the exam days are from the same neighbourhood and the same camera. Passing shows that it copes with other days, not with other countries.

## More real animals, added before the run started (28 December, 13:45)

| Set (Roboflow, CC BY 4.0) | Used for | What it is |
|---|---|---|
| Far infrared rays Animals, KawaharaLABO | teaching: 2,688 pictures, 2,139 animals (deer, wild boar, fox, cats, raccoons and others) | heat films from one forest slope in Okutama, Japan. Normal photos and films of others in the set are left out |
| Deer_Thermal_Dataset, WSDOT Thermal Dataset | teaching: 1,250 pictures, 1,958 deer | fixed heat cameras, mostly by a bridge |
| Animal Thermal, s Workspace | **second exam only** | nine films filmed from the side: wild boar, deer, wolf, cow, bobcat. They look like films of other people, so they are only measured, not taught and not published. Films from above and one with a picture in the picture are left out |

**Second exam, starting point** (every third picture, 396 pictures, 817 animals, strength 0.25): live version **245 = 30 %** (wild boar 90 of 312), 52 wrong finds; version of the big run 174 = 21 %, 15 wrong finds.

The run is now 8,000 steps, about one picture in four a real one. **Added mark 4:** on this second exam it finds at least **50 %**, and at least half of the wild boar, with no more wrong finds than the live version. Marks 1 to 3 stay.

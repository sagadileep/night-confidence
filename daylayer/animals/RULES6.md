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

## Fixed before the exams (28 December 2026, 18:00)

Last snapshot (8,000), as good as the others on the watch part (174 of 178 deer; the live version 73). Light rules set on `fair.py` only: **strength 0.18, needed evidence 2.5, no second look**: no false light in 274 s, 92 % of the set-in animals, 80 % with 1.5 s or more
(live version with its rules: 0, 87 %, 71 %).

## Exams of the deer run (28 December 2026, 18:20)

| | Before | Deer run | Mark |
|---|---|---|---|
| Real deer from the car, exam days (632) | 190 = 30 % | **600 = 95 %** | 60 %, reached |
| ... wrong finds in 356 pictures | 21 | 67. Looked at 24 of these pictures: nearly all are deer without a name, parts of a deer or the car's own edge | not reached as written |
| ... at the same 21 wrong finds | 30 % | **83 %** | |
| Nine films of others (817) | 245 = 30 % | **465 = 57 %** | 50 %, reached |
| ... wrong finds in 396 pictures | 52 | 74, many are ears and the symbols of the camera's display; at the same 52 it finds 56 % | not reached as written |
| False lights in the ten live drives | 2 | **4**: a worn crossing, two stripes, a faint patch. All flat on the road | **missed** |
| Set-in animals, `SEED=66`, stopped after 35: lights / 1.5 s or more | 29 / 27 of 34 | 32 / 31 of 35 | |
| Set-in animals, `SEED=99`, stopped after 31 | 29 / 26 of 30 | 31 / 30 of 31 | |

**Not live.** "Before" is the best earlier animal version. It never passed its exam and was never in the live program: there people and vehicles get lights, animals do not yet.

## The paint run, written before it starts

3,500 small steps (1e-4) from the deer run. Teaching roads that fool the detector are shown more often, and stripes, worn crossings, arrows and patches are drawn flat on teaching roads (`mix.py`, `paint`). No exam picture is used.
The light rules are set again on `fair.py`. **Marks:** at most 2 false lights in the ten drives and at most 5 in KAIST; real deer at least 85 % and films at least 50 % at its strength; set-in animals not worse than before (51 / 46 and 56 / 53).
The ten drives have been used many times and their four mistakes are the reason for this run, so KAIST counts more.

**Fixed before the exams of the paint run (28 December 2026, 20:00):** last snapshot (3,500); the same light rules as before came out again on `fair.py`: strength 0.18, needed 2.5, no second look (no false light in 274 s, 92 %, 80 %). Finds on empty kept-back roads fell by a third.

**First look at the paint run (20:20):** ten drives 3 false lights (limit 2): the worn crossing, one stripe, one faint patch. KAIST set03: 1 (earlier version 3). So one mark was still missed.

**Added rule, `warm.py`, fixed before the next look (20:30):** a find counts only if it is at least 12 grey steps warmer than its surroundings, less in a pale picture (rain, fog). Set on kept-back empty roads (it removes 19 % of the finds there) and on
737 real deer of the teaching evening (it removes none). The reason for looking at warmth at all were the three spots in the ten drives, so the ten drives no longer prove anything by themselves. KAIST and the real animals decide.

## Exams of the paint run with the warm rule (28 December 2026, 22:00)

| | Needed | Reached | |
|---|---|---|---|
| Real deer from the car, exam days (632) | 85 % | **600 = 95 %** (earlier version 30 %) | passed |
| Nine films of others (817) | 50 % | **475 = 58 %** (earlier 30 %) | passed |
| False lights, ten drives (133 s) | at most 2 | **2** (both on road paint: a worn crossing and a stripe), exactly at the limit | passed |
| False lights, KAIST (839 s) | at most 5 | **3** (1, 0, 1, 0, 1) | passed |
| Set-in animals, `SEED=66`: light / with 1.5 s or more | 51 / 46 of 60 | **53 / 52** | passed |
| Set-in animals, `SEED=99` | 56 / 53 of 60 | **55 / 54** | light **missed by one animal**, 1.5 s passed |

Both sets together: 108 instead of 107 lights, 106 instead of 99 with 1.5 s or more. **As written, one mark is missed, so `START_LIVE` stays as it is.** The version with animals gets its own start file, `START_LIVE_ANIMALS.bat` ([live_animals](../live_animals)).

Not solved: both false lights in the ten drives come in the same drive, on road paint. In both sets the light at over 60 km/h came for 7 of 7 animals, but mostly at 25 to 35 m, less than the way we need to stop at that speed. The films are weakest for one of the boar films, bobcats and cows.
The wrong finds on real pictures are more than before (58 instead of 21, most of those looked at are deer without a name).

## Flat or standing, `flat.py`, fixed before its exam (29 December 2026, 00:50)

Dileep saw it himself in the live test: two lights on road paint, a worn crossing stripe and one dash of a lane. Both are warm enough for `warm.py`.
**Rule:** paint lies flat, an animal stands up. The find is compared with earlier pictures, once as if it lay on the road and once as if it stood there. Far away the light needs the proof that something stands. When it is less than 5 seconds away, the light comes without a proof, so nothing near is ever held back.
Set on 315 real road patches and 417 upright set-in animals from 30 drives that are in no animal exam: a wrong proof for 1.3 % of the road patches, a proof for 77 % of the animals. A first version was thrown away: its road patches were smaller than the animals, so it had learned size.
The two lights in the ten drives are the reason for this rule, so their disappearance proves little. **Marks:** set-in animals not worse than the evening before with the same seeds: 53 / 52 (`SEED=66`) and 55 / 54 (`SEED=99`); at most 2 false lights in the ten drives. KAIST, the deer pictures and the films have no car movement, so nothing changes there.

**Exam of the flat rule (29 December 2026, 01:00):**

| | Before | With the rule |
|---|---|---|
| False lights, ten drives (133 s) | 2 | **0** |
| Set-in animals, `SEED=66`: light / with 1.5 s or more | 53 / 52 of 60 | 53 / 52 |
| Set-in animals, `SEED=99` | 55 / 54 of 60 | 55 / 54 |

**The price:** 49 of the 120 lights come later than before. All of these drives are at 26 km/h or slower, and the shortest time left among them is 2.7 s. Faster drives are unchanged.
Not shown yet: that it also helps on new roads. The two false lights were known before the rule was made. The 30 drives used to set the rule had no false animal light before either (340 s), so they cannot show it.

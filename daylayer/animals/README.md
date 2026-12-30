# Animals for the light

**State (28 December 2026):** real deer from a car 30 % → **95 %**, films of others 30 % → **58 %**, false lights in KAIST 5 → **3**, in the ten drives 2 → **0** since the program tells flat paint from standing animals (`flat.py`). One mark of seven was missed by one animal, so animals run in a separate test version, [live_animals](../live_animals), not yet in the main live program. All numbers and what is not solved: [RULES6.md](RULES6.md).

## Third try, the night of 27 December

**What is new**
- Taught on a graphics card with real heat videos of animals at night (New Zealand Wildlife Thermal Imaging, whole camera places kept back) and with 156 drives of the DSERT-RoLL set as roads without animals.
- A second look: a small network looks closely at every find, near and with its surroundings.
- Evidence over time: every picture counts for or against, and the light comes when enough has been collected.

**Exam** ([RULES3.md](RULES3.md), written before the exam material was looked at, each part run once)

| | needed | reached | |
|---|---|---|---|
| 60 animals beside the road, whole live program, nearer than 30 m: gets a light | 90 % | **85 %** (51 of 60) | failed |
| ... with 1.5 s or more left | 70 % | **77 %** (46 of 60) | passed |
| False animal lights, ten drives (133 s) and KAIST (839 s) | 1 per 5 min | **2.2 per 5 min** (2 and 5) | failed |
| Deer filmed from a moving car, Illinois, one picture | 50 % | **13 %** (27 of 208) | failed |

With 60 animals the 85 % is uncertain: it could be anything from 74 to 92 %.

**The most important number is not in the table: the light comes too late on fast roads.** Half of the lights come at 26 m or less. Below 40 km/h 37 of 46 come before our stopping distance, from 40 to 60 km/h 3 of 7, above 60 km/h **0 of 7**.

**What gave false lights:** a worn zebra stripe and a painted arrow (ten drives); hot engine parts of a scooter, a lamp beside the road and the front of a far car (KAIST, the three that were looked at). The normal camera or the radar can explain most of them:
paint lies flat, an animal stands up.

**Why it is not higher**
- The lesson was cut off. Colab ended the free graphics card after 3000 of 7500 steps of the last round. The detector used here is a mix of the last two rounds, and the second look was finished on a normal processor.
- Animals far away are only a few points tall in this heat camera (480 x 384).

**Said openly**
- The second rules ([RULES2.md](RULES2.md)) asked for 90 % in one single picture. On the check places it was clear that this would not be reached, so they count as **not passed**. They were replaced by RULES3 before any exam material was looked at.
- The animals are real heat pictures, but we set them into the drives. We have no film of an animal in front of our own car.
- The Polish animals and the Illinois film had been seen once in the first try. The New Zealand exam places were new. Everything has been seen now: the next try needs new exam material.
- Exam part 4 (single pictures, reported only) was not run, because the exam was already lost.

**A test drive to watch:** [film/Night_Confidence_Deer_Test.mp4](film/Night_Confidence_Deer_Test.mp4). At 69 km/h the light comes at 31 m, and we need about 44 m to stop. That is exactly what has to get better.

**Files:** see3.py, mix.py, teach2.py, second.py (teaching), night.py, now.py, night_colab.ipynb (Colab, GitHub only), evidence.py, animals.py (live), exam3.py, exam3_result.json, models/. live_with_animals.patch, evidence.py, see3.py and animals.py are ready for the live program.
**Data:** New Zealand Wildlife Thermal Imaging (Cacophony Project, CDLA-Permissive), DSERT-RoLL (CC BY-NC 4.0), FLIR ADAS, COCO outlines (CC BY 4.0), Missouri Camera Traps and ENA24 (CDLA-Permissive), ThermalDroneDeer (CC BY 4.0).
KAIST and Illinois only measured, no pictures published.

---

## First try, 26 December

**Where we were:** the live system knows people, bikes and vehicles. On 208 sightings of deer filmed with a heat camera from a moving car (Illinois) our two
heat programs found **none**. So today a deer gets no light.

**What was tried** ([RULES.md](RULES.md), written first): a small extra program that knows only "animal", taught with outlines of real animals drawn warm into
night heat pictures, and with real drone heat pictures of deer. A second tiny program takes a close look at every find, because the first one took lane stripes and the warm arch under cars for animals.

**Exam (new animals, new drives, strength fixed before):**

| | needed | reached |
|---|---|---|
| Real Polish deer and boar set into our drives, 10-30 m, one picture | 90 % | **56 %** (146 of 261) |
| ... at 10 / 20 / 30 m, of 87 each | | 72 / 48 / 26 |
| ... at 40 / 50 / 60 m, of 87 each | | 14 / 1 / 1 |
| Real deer from a moving car, Illinois | 50 % | **1 %** (2 of 208) |
| False steady lights, ten real drives (133 s) | at most 1 per 5 min | 0 |

**Failed, so it is not in the live program.** A looser limit does not save it: at strength 0.3 it is 220 of 261 and 19 of 208. The 14 KAIST minutes were left out, because the exam was already lost.

**Said openly:** the first exam start ran by mistake without the close look (115 of 261, 0 of 208). The table is the version that was fixed before; nothing was changed in between except that mistake.
The Illinois film was taken from a video in which the boxes of its makers had been painted out by us, it is heavily compressed and very low in contrast, so it is a hard and not a perfectly clean test.
Both exam sets have now been seen once. A new try needs new exam material or has to say so.

**What it teaches us:** drawn animals are not enough. It needs real heat pictures of animals from the road side, and longer teaching on a graphics card.
The Ford set (26,127 heat pictures of deer from a car at night, arXiv 2304.05345) would be exactly right, but it is not public.

**Files:** shapes.py, compose.py, make.py, again.py (teaching pictures), teach.py, teach_closer.py, choose.py, choose2.py (strength), exam.py, exam_result.json; animals.py, live_with_animals.patch and
deer_drive.py (ready for the live program once the exam is passed; system.py tests that and has not been run yet).
**Data:** COCO outlines (CC BY 4.0), Missouri Camera Traps and ENA24 (CDLA-Permissive), ThermalDroneDeer (CC BY 4.0), Polish deer and boar by Popek and others (MIT), DSERT-RoLL (CC BY-NC 4.0).
The Illinois film has no licence: only measured here, not published and not used for teaching.

**Third round, full lesson (27 December 2026):** better on the same 60 set-in animals (51 to 53 lights, 46 to 51 in time), worse on the unknown Illinois film (27 to 15 of 208). Still not in the live program. Files: `models/*_round3.onnx`, `results_round3/`, `repair.py`. See the diary.

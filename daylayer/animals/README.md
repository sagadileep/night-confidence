# Animals for the light: first try, exam failed (26 December 2026)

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
**Data:** COCO outlines (CC BY 4.0), Missouri Camera Traps and ENA24 (CDLA-Permissive), ThermalDroneDeer (CC BY 4.0), Polish deer and boar by Popek and others (MIT), DSERT-RoLL (CC BY 4.0).
The Illinois film has no licence: only measured here, not published and not used for teaching.

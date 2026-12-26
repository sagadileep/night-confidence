# Can this person get in our way? Rules, written before the exam (26 December 2026)

The light may only come on when there is something to worry about ([LIGHT.md](LIGHT.md)). Everybody else gets a small quiet mark.

**Data:** [PIE](https://github.com/aras62/PIE) (Rasouli et al., ICCV 2019, MIT licence): about 8 hours of city driving in Toronto, 1,842 people, for each one a box in every picture and a mark when he crosses the way of the car. Day drives, but only numbers are used, no pictures: how people walk near a car is what counts here. (Our own night drives have too few crossings: 5 in half of the data. That was tried first and thrown out.)

**From the numbers to places:** distance from the height of the box, the car's way from its speed and its turning sensor.

**What the program may know:** only the past. Where the person is beside our curve, how he walked in the last second, how many seconds until we are there, how far he would have to walk. **Not** the car's speed itself: the driver may already be braking for him, then the program would only learn from the driver. (Checked: without speed and distance it is just as good.)

**Two parts:** sets 01, 02 and 04 for learning and choosing (93 people in our way, 575 not). Sets 03, 05 and 06 are the exam, **one try**, untouched until now.

**Who counts:** people whom the car (faster than 2 m/s) would reach within 5.5 s.
- *In our way:* marked as crossing the car's way in at least 3 of these moments.
- *Not in our way:* never marked, and not listed as crossing.

**Counted:**
1. *In time:* light at least 2.5 s before we are there, or within half a second after he first counts.
2. *For nothing:* people not in our way for whom the light came on at all, and the share of pictures.

**Compared with the old rule:** light for everybody within 5.5 s.

**It is taken over if** in the exam (a) it is in time for at most 5 of 100 people fewer than the old rule, and (b) at most half as many people not in our way get the light.

On the learning part (each drive judged by a version that never saw it): in time 88 of 93 (old rule 90), for nothing 262 of 575 people (old 571), 14.5 % of the pictures (old 94.4 %).

---
# Result of the exam: failed, by one person (26 December 2026)

| Exam (30 videos, one try) | Old rule | New rule |
|---|---|---|
| People in our way: light in time | 64 of 64 | **60 of 64** |
| People not in our way: light for nothing | 658 of 664 | 225 of 664 |
| ... share of the pictures | 95.6 % | 13.4 % |

(b) is passed easily. (a) allows 5 of 100 fewer, it is 6. **So this version is not taken over.** The four were people who stepped out late, with the car already close (light 1.8 to 2.0 s before, one never).

# Second version, and its own exam (written before it)

**Changed:** learned from all six sets, and a lower limit: on at 0.35 instead of 0.5. Chosen on PIE with each video judged by a version that never saw it: in time **155 of 157** (old rule 154), people for nothing 796 of 1,239 (old 1,229), pictures 33 % (old 95 %). So it is not less safe than the old rule there, and three times calmer.

**New exam, one try:** the labels of [DSERT-RoLL](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL), 182 drives in Korea, day and night, another country, car and sensor. The car's real way is known from the recording.
- *In our way:* at a moment when we would be there within 5.5 s he is less than 1.5 m beside the middle of the way the car really takes.
- *Not in our way:* never less than 3 m in these moments. In between: not judged.
- *In time* and *for nothing* as above.

**It is taken over if** (a) it is in time for at most one person fewer than the old rule, and (b) it is on in at most half as many pictures of people who are not in our way.
There will be only few people in our way here (about 5 to 15). So this exam can find a big mistake, not a small one.

# Result of the second exam: passed (26 December 2026)

| 182 drives, 35 minutes | Old rule | New rule |
|---|---|---|
| People in our way: light in time | 4 of 4 | **4 of 4** |
| People not in our way: light for nothing | 77 of 78 | **22 of 78** |
| ... pictures with the light on | 2,499 | **606** |

It is taken over and runs in `live.py`. **Read with care:** only 4 people in our way, 3 of them in the same drive. So the safety side rests mostly on PIE (155 of 157), and there it was also used for choosing. Some people who never came into our way still get the light, for example when they stand close to the road or when we are turning. That is meant to be so.

## In the live system, with its own finds (17 dark drives)
Pictures with the light on: **86 instead of 244**. People who get the light: 9 instead of 17. The one person who really came into our way (0.2 m, we were turning) had it in all 15 pictures, first 5.3 s before.

![Left: quiet marks. Right: light](../../docs/way_light.jpg)

Film: [Night_Confidence_Who_Gets_The_Light.mp4](../../Night_Confidence_Who_Gets_The_Light.mp4) (recorded drives, worked out afterwards, imitated driver)

# When the light comes on, everyone has to be able to believe it (26 December 2026)

**Decision (Dileep):** the light means "here is something to worry about". Nobody has to check it first. If it is wrong now and then, slowing down a little does no harm. But it must be wrong as rarely as possible.

So the question is: how often does it call for nothing?

## 1. The live system, 17 dark drives (3 minutes)
Ten drives with people and seven quiet ones ([DSERT-RoLL](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL)). A call = one person whom the light would point at.

| | Before | Now |
|---|---|---|
| Calls | 17 | 15 |
| Real people | 15 (one of them has no label, checked by eye) | **15** |
| For nothing | 2 | **0** |

Both wrong calls were weak finds that lasted a single picture, one of them a tree trunk. **New rule in `live.py`: the light needs one very clear find (0.7 or more) or two pictures in a row.** Two real people are called 0.1 s later, nobody is lost.
**Weak:** the rule was made after seeing these two mistakes, on the same drives. "0" is not a promise. It needs new drives.

## 2. The heat camera alone, long night drives (14 minutes)
[KAIST](https://soonminhwang.github.io/rgbt-ped-detection/) sets 03, 04, 05, heat detector and tracking as in the [second eye test](RULES_EYE_TEST2.md). This detector never learned from that camera. All 390 calls were looked at one by one in the heat and the normal picture.

| | Calls |
|---|---|
| Clearly real people or riders | 376 (96 %) |
| Not clear, also enlarged | 11 |
| Clearly wrong | **3** (twice the same parked bicycle, once parked motorbikes) |

So it is wrong about once in 4 to 5 minutes, at worst once a minute. One person can be called more than once. The new rule of part 1 is not used here.
**People it did not see:** of 26 pieces without any find, 2 had a person after all (one near, one far) and 3 more were doubtful.
**Weak:** I, the assistant (AI), judged the pictures, nobody else checked it.

## 3. What this shows
**The light is seldom wrong. The bigger problem is that it is right too often:** 390 calls in 14 minutes, about 28 a minute. In the 17 drives, 9 of the 15 real calls were people more than 8 m to the side, and only one really came into our way later. (Corrected: here it first said that nobody was in our lane. That looked only at the place at the moment of the call, not at our turn.) A light that comes on for everyone on the pavement will not be believed for long, even if it is right.

**Done the same day:** the light now comes on only when a person can get in our way. Everybody else gets a small quiet mark. How, and both exams: [RULES_WAY.md](RULES_WAY.md).

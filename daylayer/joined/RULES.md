# One system: thermal, normal camera, radar, memory. Rules, written before the first result (25 December 2026)

**Question:** does everything together find more people than the best part alone, at the same number of false alarms?

- **Test:** the ten night drives of DSERT-RoLL that every detector was tested on, same pictures, 377 labelled people up to 60 m, same scoring (`rain.score`, box overlap 0.3), same corrected list of unlabelled people, 1 false alarm in 10 pictures.
- **Parts:** old thermal detector, rain detector, both together (the best so far: rain 60 %, dry 76 %, all 74 %), normal camera detector alone.
- **Joined:** every find of any camera becomes a candidate. It gets one strength from: both thermal detectors, the normal camera at the same place, radar echoes at the same place (number, own movement), whether its size fits its distance, and memory. Memory uses **past pictures only**.
- **No drive is judged by a system that has learned from it:** the weights are learned on nine drives, the tenth is tested, ten times.
- **The laser is not used**, because the labels were made with it.
- **Passed** if joined is at least as good as the pair in rain, on dry nights and overall, and at least 3 points better overall. Reported whatever comes out.
- **What each part brings:** the same test with one part taken out.
- **Known weakness:** these drives have been used in earlier tests, and rain is 3 drives. This decides what we build with. It is not yet proof for new roads.

---
# Result of the first test, and an error found in our own test (25 December 2026, evening)

First test: joined 78 % (rain 65 %, dry 80 %), pair 74 % (60 %, 76 %). **Passed, 3.7 points better.** By chance this gain would range from about -1 to +10 points (ten drives drawn again and again), so it is likely, not certain.

**Error found:** 35 of the 377 people stand outside the thermal picture. The normal camera sees wider. The dataset gives them an empty thermal box, and every thermal detector was marked "missed" for them. All thermal results so far were therefore a little too low.

## Rules for the second test, written before its result
- **Test A, inside the thermal picture:** only the 342 people the thermal camera can have in its picture. For all methods, this replaces the old numbers.
- **Test B, the whole view of the car:** all 377 people in the wide picture of the normal camera. The joined system may now also use the normal camera, radar and memory outside the thermal picture. The place of the 35 is calculated from their labelled position. Everything a method reports there wrongly counts as a false alarm.
- Nothing else is changed: same weights method, same features (plus one: outside the thermal picture or not), same 1 false alarm in 10 pictures.
- **Passed** if joined is at least as good as the pair in rain, on dry nights and overall in both tests, and at least 3 points better overall in both.
- False alarms outside the thermal picture were never checked for unlabelled people. This counts against joined, not for it.

## Correction to test B, and test C (written after the result of A and B, before the result of C)
- Test B came out with 351 people, not 377. Of the 35 people outside the thermal picture, 10 are in the normal camera's picture (9 of them completely). **25 are outside both cameras**, beside the front of the car. No camera can find them in that moment. B stays as it is, with 351.
- **Test C, memory beside the car:** all 35 moments (9 different people) outside the thermal picture. The system may use only what it found earlier in the drive: finds above the alarm limit of test B, their place from picture, size and radar, and the car's own movement. After the person leaves the picture, the place is kept for 3 seconds.
- **Remembered** if the kept place is within 2 m of the labelled place. A kept place outside the thermal picture (up to 60 m, up to 62 degrees to the side) with no labelled person within 4 m is a **false memory**.
- Without memory the result is 0 for the 25 by definition. No pass mark: nine people are too few. The numbers are reported.

## Test C, first result and one repair (25 December 2026, evening)
First result: right place in 24 of 35 moments, 17 of 25 outside both cameras, but 246 false memories in 449 pictures. The film showed why: the memory kept several old copies of the same person, also at places the thermal camera could see were empty.
**Two rules added, before counting again:** (1) a new find belongs to a known person if the direction fits (1 m plus 3 % of the distance) and the distance is at most 1.5 times off; copies that fit each other are joined. (2) A place inside the thermal picture with nobody found there for half a second is forgotten. Outside the picture it stays 3 seconds as before. Both results are reported. This was changed after seeing the first result, so the second one is a repair, not an independent exam.

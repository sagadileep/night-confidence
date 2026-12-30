# Can it stop in time at 100 km/h? Rules (30 December 2026, written before counting)

**Goal:** at night, 9 of 10 people are noticed early enough to stop at 100 km/h. **Theory** ([page](../people_run/THEORY.md)): a person must be about 20 points tall. At 97 m that is 8 points in our present heat camera and about 22 in the sharp one, so the present one must fail and the sharp one should pass.

**Pictures** (LYNRED Mobility Dataset, private, only numbers here; never used to teach the detector counted here):
- People: all 6 night recordings with known distance (country and city, summer and winter; a man, a woman, a man with a dog; one person crosses the road), 24 labelled pictures for each distance up to 200 m.
- False alarms: all 1,889 night traffic pictures of four drives.

**Cameras:** `sharp` = the picture as it is (1,200 picture points for 1 m at 1 m, 30° wide). `present` = the same picture shrunk to the sharpness of our camera (439). `both` = the light comes when one of the two says so.

**Detector:** one frozen detector, the old one (`eval/MULTICAM.md`). Nothing is taught.

**Strict alarm limit:** at most 1 false find in 100 pictures for the whole system (ten times stricter than before). For `both` each camera gets half of it. The same with 1 in 10 is shown beside it.

**Drive up to the person:** 3 looks a second. For each look one picture is drawn from the recording of the next larger distance (never closer than the car really is; no recording = not seen). The light comes when the person is found in two looks one after the other. A find counts if its middle lies on the person (4 points margin) and it is half to twice as tall. 2,000 drives per recording and speed.

**In time:** the light comes before 1.5 s reaction plus braking with 7 m/s² (dry): 35 m at 50 km/h, 69 m at 80, 97 m at 100, 129 m at 120. Wet (5 m/s²) beside it.

**Marks**
1. `both` at 100 km/h, dry: in time in at least 90 of 100 drives, mean of the 6 recordings.
2. No single recording below 75.
3. `present` alone at 100 km/h stays below 10. If not, the theory is wrong.

**Known limits, before counting:** 6 recordings with few different people. The camera stands still, the road is free and straight, the person is in full view. So this is the best case, not normal traffic. The people in the picture and the false alarms come from different places. How long false finds stay is not in it: the traffic pictures are far apart in time.

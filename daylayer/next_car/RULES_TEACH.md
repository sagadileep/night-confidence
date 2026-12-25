# Teaching the thermal detector the thermal camera of this car. Rules, written before the teaching (25 December 2026)

**Why:** on this car the thermal camera added almost nothing ([result](RESULT.md)). Our thermal detectors had never seen this camera.

**Teaching:** only the learning part (clear nights). 70 % of its recordings teach the detector, 30 % are kept back for the weights that join the sensors, so that these weights never judge pictures the detector has learned from. Fog and snow stay unseen.

**Labels:** the two cameras are not in step, so a label is up to 40 pixels off to the side in the thermal picture. A label is used only if a find of the right height and size stands close enough; the find then gives the exact place. A strong find of the right size and height may be up to 60 pixels off (in groups the first check missed many of these). Strong finds on a labelled car are taught as "not a person". People that cannot be lined up, and strong finds nobody has labelled, are painted over, so that the detector does not learn "nobody" there. Two rounds: the detector of round 1 lines up more people for round 2. Start: our old thermal detector.

**The new detector is a third voice.** Old and rain detector stay.

## Test, on the test part (4,437 moments), one try
Compared are two versions with the same joining (`join2.py`, "everything"), the same weights part (the 30 %) and the same false alarms (1 in 10 pictures): **with** and **without** the new detector.

**Passed** if
1. the thermal camera alone (all its detectors) finds at least 10 points more than before, and
2. everything together finds more than without the new detector, and the 90 % range of this gain, drawing recordings again, stays above 0, and
3. in no weather it is more than 1 point worse.

Also reported: control without any thermal find (what does the thermal camera add now?), distances, city and outside, darkest pictures, fixed alarm limit, luck check.

**Known weakness:** this test part has been counted before (three times). Nothing is chosen with it here, but it is no longer fresh. Whether the new detector also helps on the Korean drives is a separate test.

**Result:** failed. [Numbers and reason](RESULT.md)

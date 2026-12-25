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

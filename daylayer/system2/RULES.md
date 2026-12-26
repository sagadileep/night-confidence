# System 2: everything combined. Rules, written before its result on the ten drives (26 December 2026)

**Combined:** both thermal detectors, normal camera, radar, light at the place, corrected distance (people look about 4 pixels too tall in the heat picture), a new memory (a place on the road for every person, from size, radar and the car's own movement), and learning from more night drives.

**Repaired:** people standing side by side stay separate in every step ([found on the other car](../next_car/RESULT.md)).

**Developed only on the 32 night exam drives** (their scores are used up by this). Tried there and thrown out because it brought nothing: looking at the far road a second time enlarged (90 instead of 89 people), decision trees, stronger smoothing of the weights. On these drives: old system 70.0 %, system 2 72.2 % in snow, 71.7 to 73.1 % when it learns from the other exam drives too.

## Test, one try
- The ten night drives, 342 people, same scoring and same list of unlabelled people as always, 1 false alarm in 10 pictures. No drive is judged by weights that learned from it: learned on the other nine and the 32 exam drives.
- **Old system:** 86.0 % (rain 80.0 %, dry 86.9 %). For fairness it is also learned again with the same additional drives.
- **System 2 replaces the old one only if** it finds more people than both versions of the old system overall, and is not more than 1 point worse than the published old one in rain or on dry nights.
- Also reported: 5 and 3 false alarms in 100 pictures, distances, each part taken out, how exact the place of a person is, the range when drives are drawn again.
- **Known weakness:** these ten drives were used often before to build the old system. New roads would be better proof.

# Exam for holding on (1 s, only while a weak find is there). Rules, written before the count (30 December 2026)
The rule comes from [RESULT_HOLD.md](RESULT_HOLD.md) (79.3 to 83.7 on old drives, chosen after the count). Nothing in it is changed.

**Search for new drives.** Wanted: heat, laser, radar, night, people. Found: 23 more labelled night drives of DSERT-RoLL, but with one person in them. No other public set with all of these and labelled people was found in four searches. So the exam has two parts:

**Part B, people (first).** KAIST Multispectral Pedestrian, sets 03, 04, 05: five night drives in Korea, another car and heat camera, about 14 minutes without a break. The detector (`start.pt`) never learned from them and the rule was never tried on them. Only heat, no laser or radar: this tests the rule, not the whole system. Pictures 0.3 s apart as before. The car's movement is not recorded, so the shift between two pictures is measured in the heat picture itself.
- People: outlines made from the makers' hand labels ([tight masks](https://huggingface.co/datasets/Suranjan-G/tight_kaist_pedestrians), CC BY 4.0). No laser was used for them.
- Counted from 45 picture points height (about 35 m), because smaller people often have no label. Groups that melt into one outline (wider than 0.8 of the height) are left out for both.
- Find at the person as before (light at the person). Limits: 1 false find in 100 and in 10 pictures, set again for each version.
- The strongest false finds of both versions are looked at together, without knowing the version; clear people are taken out for both.
- Range: 30 s pieces drawn again 1,000 times.
**Marks B:** strict gain at least 3 points, lower end of its 90 % range above 0, loose not worse.

**Part A, false finds (only if B is passed).** The 23 new Korean drives with all sensors, without the second heat detector, which learned from some of them. Limits fixed on the 42 old drives. Mark: at most 2 false finds in 100 pictures.

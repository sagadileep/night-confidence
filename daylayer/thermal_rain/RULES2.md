# One detector for rain and dry (run rain2): rules, written before the run

Run rain1 left two detectors: the old one (good on dry nights) and B (good in rain). Two are slower than one and harder to trust.

**C:** starts from the old detector (`start.pt`), sees the same pictures as B, with a small learning rate, for 12 rounds. The last round is used.

**First test:** the same 10 night drives, the same score. C replaces the pair only if it reaches at least 55 % in rain **and** 70 % on dry nights **and** 70 % overall (the pair: 60, 72, 71). These drives have now been looked at twice, so this is a check, not proof.

**Second test, the exam:** the Hamilton recordings (CMHT, McMaster University, CC0): another country, another car, night rain. No detector of ours has seen them and no detector was run on them before these rules were written. Score as before: labelled people within 60 m, 1 false alarm in 10 pictures, with the old detector, B, the pair, C and the normal camera. Overlap 0.3 or the centre of the find inside the labelled box, because the labels were made in the laser and moved into the thermal picture, and they are visibly off by some pixels.

`start.pt` learned from Teledyne FLIR ADAS and ZUT-FIR-ADAS pictures. For research only, whose terms apply.

---
**Result of rain2 (25 December):** C reached 56 % in rain, 66 % on dry nights, 64 % overall. It misses the limits for dry and overall, so it does **not** replace the pair.

**Written before the next test:** one detector M whose inner numbers are the plain average (half and half) of the old detector and C. Known method for keeping old skills after further training. Only this one mix is tested, no other shares are tried on these drives. Same limits as above.

M (the average) reached 31 % in rain, 75 % on dry nights, 68 % overall: also not passed.

**Repairing the test, written before judging:** a look at the false alarms showed real people without a label. All false alarms of every detector (old, B, C, M), down to a level of 1 in 4 pictures each, are pooled, duplicates joined, shuffled, and judged from the picture without showing which detector they come from or how sure it was. "Clearly a person" is taken out of the false alarms for every detector alike (neither counted as found nor as false). Anything doubtful stays a false alarm. The limits stay the same. The judge is the AI assistant, not a second human: a weakness.

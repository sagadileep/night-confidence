# One detector for rain and dry (run rain2): rules, written before the run

Run rain1 left two detectors: the old one (good on dry nights) and B (good in rain). Two are slower than one and harder to trust.

**C:** starts from the old detector (`start.pt`), sees the same pictures as B, with a small learning rate, for 12 rounds. The last round is used.

**First test:** the same 10 night drives, the same score. C replaces the pair only if it reaches at least 55 % in rain **and** 70 % on dry nights **and** 70 % overall (the pair: 60, 72, 71). These drives have now been looked at twice, so this is a check, not proof.

**Second test, the exam:** the Hamilton recordings (CMHT, McMaster University, CC0): another country, another car, night rain. No detector of ours has seen them and no detector was run on them before these rules were written. Score as before: labelled people within 60 m, 1 false alarm in 10 pictures, with the old detector, B, the pair, C and the normal camera. Overlap 0.3 or the centre of the find inside the labelled box, because the labels were made in the laser and moved into the thermal picture, and they are visibly off by some pixels.

`start.pt` learned from Teledyne FLIR ADAS and ZUT-FIR-ADAS pictures. For research only, whose terms apply.

# One detector for rain and dry? Result of run rain2 (25 December 2026)

> **Correction, 25 December 2026:** 35 of the 377 people on these ten drives are not in the thermal picture, 25 of them in no camera picture. They were counted as missed, so the percentages here are too low for every detector. Corrected numbers: [joined/README.md](../joined/README.md).

Rules, written before each step: [RULES2.md](RULES2.md). Same ten night drives, 377 labelled people, 1 false alarm in 10 pictures.

**The test was repaired first.** Many "false alarms" were real people without a label. The false alarms of all detectors were pooled, shuffled and judged without showing which detector they came from: 38 of 240 were clearly people and no longer count as false, for every detector alike ([unlabelled_people.json](unlabelled_people.json)). The judge was the AI assistant, not a second human.

| Repaired test | Rain (55) | Dry (322) | All (377) | One detector? |
|---|---|---|---|---|
| Old detector | 5 % | 76 % | 66 % | yes |
| B, trained with rain | 64 % | 55 % | 56 % | yes |
| C, old detector trained further on rain (rain2) | 62 % | 68 % | 67 % | yes |
| M, average of old and C | 36 % | **78 %** | 72 % | yes |
| **Old and B together** | **60 %** | **76 %** | **74 %** | no, two |

Before the repair: C 56 / 66 / 64, M 31 / 75 / 68, the pair 60 / 72 / 71.

- **C and M miss the limits** (55 in rain, 70 dry, 70 overall), with and without the repair. The pair stays.
- These drives have now been used several times. New rain drives with good labels are needed before any stronger claim.
- **Hamilton test: no result.** 57 labels of 5 people, but only one person has a correctly placed box. All detectors find him in 30 or 31 of 32 pictures.

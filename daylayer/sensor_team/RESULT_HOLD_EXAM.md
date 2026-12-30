# Exam for holding on: result (30 December 2026)
[Rules and marks](RULES_HOLD_EXAM.md), written and pushed before the count. The rule was not changed: a find keeps its best strength of the last second as long as a weaker find is still at its place.

## Part B, people: passed
Five night drives (KAIST, sets 03, 04, 05), another car and heat camera, 2,800 pictures, 2,286 labelled moments of people from 45 picture points height (about 35 m). Only the heat camera. The detector never learned from these drives, the rule was never tried on them. No laser was used for the labels.

| At 1 false find in 100 pictures | Without | With holding |
|---|---|---|
| **All** | 78.4 | **83.3** |
| Set 03 | 83.4 | 87.4 |
| Set 04 | 69.9 | 76.0 |
| Set 05 | 87.6 | 91.4 |

| Mark | Result | |
|---|---|---|
| Strict gain at least 3 points | 4.9 | reached |
| Lower end of the 90 % range above 0 | 2.2 (upper 7.1) | reached |
| Loose limit not worse | 88.8 and 88.8 | reached, but says nothing: there are fewer false finds than the limit allows, so every find counts |

**Unexpected:** of 249 strongest "false" finds, looked at without knowing the version, 184 are clearly people whom the makers did not label. They were taken out for both versions. All finds above the strict limits were looked at. In 11 % of the labelled moments the detector finds nothing at all; holding cannot help there.

**Read with care:** this tests the rule with a heat camera alone, not the whole system. Judged by eye by one person (the AI). In many moments the same people are seen again and again; the range is from 30 s pieces drawn again.

Data: KAIST Multispectral Pedestrian (Hwang et al., CVPR 2015), CC BY-NC-SA 4.0, no pictures here. Outlines: [tight masks](https://huggingface.co/datasets/Suranjan-G/tight_kaist_pedestrians), CC BY 4.0.

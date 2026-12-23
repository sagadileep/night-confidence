# Day view version 10: many people, sharper picture

A bus stop and a zebra crossing in Seoul at night, with up to six people in view. Same method as [version 9](../v9/README.md). The film is private: the STheReO recordings carry no clear permission to publish pictures.

## New
- **Many people at once:** everybody keeps an own track. Neighbours are matched together, by direction and distance.
- **A real gap:** this recording has no thermal pictures for 2 seconds. Two people were remembered and picked up again afterwards as the same tracks (no labels exist here to prove it, checked by eye).
- **Memory check without labels** (`gap.py`): hiding people for 2 seconds and comparing with where they were seen next, the direction was off by 1.0 degree (median, 19 cases, 5 people), against 2.7 if they had stood still. After 1 second 0.5 against 1.1.
- **Sharper:** the daytime pictures go through a small super-resolution network (Real-ESRGAN general, mixed with a quarter of the original). It can change small details such as text on signs.
- **Cleaner removal** of that day's car and bus (`day3.py`, `day4.py`, `post.py`).

## Limits
- The thermal camera found people in 143 of 164 pictures (21 have no thermal picture), the normal camera in 79, mostly at the lit crossing. These are counts of finds, not checked against labels.
- The last metres before the crossing are left out: that day's bus covered too much. Handover between day pictures is still softly visible near the end.
- Calculated afterwards, many seconds per picture.

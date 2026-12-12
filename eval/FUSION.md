# Combining thermal and normal camera, and a calm alert threshold

My design rule: use every source the car has, trust each as much as it deserves, and show
*less* when unsure. This test combines the two cameras of the same moment and asks how
many nearby pedestrians the HUD can show while keeping false alarms low.

## Setup

- **Data:** the FLIR aligned test pairs (same as [THERMAL.md](THERMAL.md)): 311 night and
  702 day frames, thermal and normal camera of the same moment, same pixel frame.
- **Detectors:** thermal = the thermal-trained YOLOv8s; normal camera = the day + night
  BDD100K model from [RESULTS.md](RESULTS.md) (on these images it scored about the same as
  the original model).
- **Fusion** ([fusion.py](fusion.py)), per frame: boxes of the two cameras that overlap
  (IoU ≥ 0.5, same group) count as one object, with a combined score
  1 − (1 − thermal) × (1 − camera) ("noisy-OR": two weak hints make a strong one).
  A box seen by one camera keeps its own score.
- **Calm HUD:** for every alert threshold, the share of nearby people found (≥ 43 px tall)
  and the number of false alarms per frame. The question: how many people at a fixed
  false-alarm budget?

## Results: nearby people found at a false-alarm budget

![Fusion at night](../docs/eval_fusion_night.png)

| False alarms per frame (people) | ≤ 0.05 | ≤ 0.1 | **≤ 0.2** | ≤ 0.5 |
|---|---|---|---|---|
| **Night**, normal camera | 36% | 45% | 51% | 58% |
| **Night**, thermal | **68%** | 74% | **82%** | 90% |
| **Night**, fused | 63% | 76% | 82% | 89% |
| **Day**, normal camera | 26% | 35% | 50% | 71% |
| **Day**, thermal | 53% | 67% | 74% | 85% |
| **Day**, fused | **57%** | **69%** | **77%** | **86%** |

**What this shows:**
- **At night, thermal does almost all the work.** Adding the normal camera changes little
  (−5 to +2 points). The camera does catch about **1 in 4 of the people thermal misses**
  (32 of 142 at night), but it also brings its own false alarms, so the total barely moves.
- **By day, fusion helps a little** (+2 to +4 points at the same false alarms).
- **The calm-HUD setting:** thermal at a threshold of about **0.6** finds **82% of nearby
  people at night** with at most 0.2 false alarms per frame.

## Honest notes

- "Per frame" is strict. In a video, a false box that flickers for one frame could be
  hidden by requiring an object to appear in, say, 3 of 5 frames, which should cut false
  alarms a lot. These FLIR frames have gaps, so that was not tested here.
- The thresholds were picked on the same test frames, so they are slightly optimistic.
- The camera's real value may be elsewhere: as a backup when thermal is weak (hot nights,
  low heat contrast) and for colours (brake lights, signs), which this test does not measure.

## Decision

At night, **thermal leads**. The normal camera confirms and backs it up. The HUD uses an
alert threshold of about 0.6 for a calm view. Next: confirm objects over several frames to
cut flickering false alarms.

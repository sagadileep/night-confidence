# Real German night drives (ZUT FIR ADAS)

The first test on real, continuous night driving in Germany, with the steady-warning rule from
[RANGE.md](RANGE.md) applied over time.

**Data.** ZUT FIR ADAS (Tumas et al., West Pomeranian University of Technology), Germany part:
the three night drives (Berlin 23:08, Berlin 23:14, Berlin → Szczecin 23:57, frost, +4.5 °C).
**19,727 thermal frames, 110 minutes of driving, 8,211 labelled people** (pedestrians, cyclists,
motorcyclists, scooter riders). The camera is 320×240, so people are small. The car's speed comes from the CAN bus.
Labelled frames come every 10th camera frame (about 3 per second). A new camera and country for the model:
it was trained only on FLIR (USA, 640×512).

**Method.** The thermal-trained model (exported to ONNX, same scores to 3 decimals) ran on the user's laptop
straight from the zip ([zut_run.py](zut_run.py)); scoring in [zut_score.py](zut_score.py), numbers in
[results/zut_night.json](results/zut_night.json).
- A person counts as found at IoU ≥ 0.3. Occluded people, body parts and unknown objects are ignored.
- **Steady rule:** seen in 2 of the last 3 labelled frames (one second). This is the 3-of-5 rule at 15 fps stretched to 3 fps.
- People are followed from frame to frame. Only people visible for at least 1 s count (736 people).
- A **false warning** = a detection that matches no labelled person and passes the steady rule.

## Results

| | Calm threshold (0.43) | Strict threshold (0.6) |
|---|---|---|
| People found, single frame | 59% | 44% |
|  … people 30+ px tall | 64% | 49% |
|  … people 15–30 px tall | 20% | 7% |
| False alarms per frame | 0.040 | 0.010 |
| **People with a steady warning** | **68%** (503 of 736) | 53% |
| … warned within 1 s of first being visible | 91% (median 0.33 s) | 88% |
| **False steady warnings** | **8.6 per 10 min** | **1.4 per 10 min** |

**What it shows:**
- **The steady rule works on real video:** when a person is warned, it happens fast: half of them in a third of a
  second, 9 in 10 within 1 second of first being visible.
- **Real problem 1: the camera change again.** On FLIR (the training camera) thermal found 93% of nearby people at
  night. On this low-resolution, frosty German camera it is 59% (64% for larger people). Same lesson as KAIST: the
  model must be trained on several thermal cameras.
- **Real problem 2: false warnings in the city.** At the calm threshold, 8.6 false steady warnings per 10 minutes is
  too many for a calm HUD. At 0.6 it drops to 1.4, but then only 53% of people are warned. Looking at 16 random
  false warnings: most are thin warm objects (posts, poles, parts of parked cars); a few look like real people
  the dataset did not label. So the true false-warning rate is somewhat lower than measured.
- **City vs motorway:** the false warnings come mostly from the city. Per drive, at the calm threshold:
  Berlin city (43 min) 17.2 per 10 min; Berlin → Szczecin, mostly motorway up to 180 km/h (61 min), **3.1 per 10 min**;
  at the strict threshold 3.3 and **0.2 per 10 min**. On the fast road, where the long warning distance matters, the
  HUD is already calm.
- **Speed:** almost all labelled people in these drives are passed below 50 km/h (city). The motorway part has
  almost no people, as expected. So this data cannot test 100–120 km/h; the range work stays with
  [RANGE.md](RANGE.md).

## Cutting false warnings without new training

Tested on the same Berlin night results (calm threshold 0.43 unless noted; people warned / false steady warnings per 10 min):

| Change | People warned | False warnings per 10 min |
|---|---|---|
| Today's setup (2 of 3 frames, 0.43) | 68% | 8.6 |
| Drop boxes wider than a standing person (height < 1.5 × width) | 68% | **7.0** |
| Threshold 0.5 | 63% | 4.9 |
| Stricter rule: 3 of the last 4 frames | 58% | 2.9 |
| Speed-adaptive: 0.55 below 50 km/h, 0.43 above | 60% | 3.6 |
| Threshold 0.6 | 53% | 2.9 (city) |

- **The shape check is free:** false warnings drop by about a fifth with no people lost. Most false boxes are squat or
  small (posts, parts of parked cars); people are 1.7–3.3 times taller than wide.
- **Everything else is a trade-off:** fewer false warnings always cost warned people. Threshold, stricter frame rule or
  speed-adaptive threshold all land on the same curve.
- So the real fix is the model itself (training on this camera), not the warning rules. That run is in progress
  ([train_multicam_colab.ipynb](train_multicam_colab.ipynb)).

## Limits
- One dataset, one camera, three drives, frosty November nights in Berlin and Brandenburg.
- About 3 labelled frames per second, not the full 30. A real system sees 10× more frames, so the steady rule
  can fire sooner.
- Some "false" warnings are unlabelled people (see above).
- No images from the dataset are published here; only the numbers.

## Next
Train the thermal model on FLIR + KAIST + ZUT together (ZUT's other drives, day and Hamburg, can be training data),
then test again on these night drives.

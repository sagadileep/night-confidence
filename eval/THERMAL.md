# Thermal camera vs normal camera at night

The concept's main claim: a thermal camera sees people and animals at night that a
normal camera misses. This test checks it on real data, with the same scenes filmed by
both cameras at the same moment.

## Setup

- **Data:** FLIR ADAS dataset (Teledyne FLIR), the *aligned* version by Zhang et al.
  (2020): thermal and normal-camera images of the same moment, cropped to the same
  view, 640×512, with labels for people, bicycles and cars. Real drives on California
  streets. Test split: 1,013 frame pairs, **311 at night** and 702 by day.
  No dataset images are stored in this repo.
- **Night vs day:** the pairs have no tag, so night = dark sky in the top of the normal
  image, smoothed over neighbouring frames and checked by eye ([flir_prep.py](flir_prep.py)).
- **Detector:** the same YOLOv8s as in the prototype, with its normal COCO weights. It
  was **never trained on thermal images**; thermal frames go in as grey pictures.
- **Scoring:** as in [RESULTS.md](RESULTS.md): IoU ≥ 0.5, score ≥ 0.25. "Nearby" = at
  least 43 px tall (the same 60 px rule, scaled from 720 to 512 px image height).
- Ranges in brackets: 95% bootstrap intervals over frames (400 resamples, paired by scene).

## 1. At night, thermal finds far more people

![Thermal vs normal camera at night](../docs/eval_thermal_vs_normal.png)

| At night, same scenes | Normal camera | Thermal camera | Change |
|---|---|---|---|
| People, nearby found | 60.5% | **84.2%** | **+23.7 pts [+19.4, +27.8]** |
| People, AP50 | 0.46 | **0.81** | +0.35 [+0.31, +0.38] |
| People, false alarms per frame | 0.62 | **0.44** | fewer |
| Vehicles, nearby found | 76.5% | **84.9%** | +8.4 pts [+3.8, +12.5] |
| Vehicles, AP50 | 0.48 | 0.73 | +0.25 [+0.22, +0.28] |
| Cyclists & motorbikes, nearby found | 34.5% | 34.5% | only 29 nearby: no conclusion |

With a model that has never seen a thermal image, thermal finds **about 24 more nearby
pedestrians out of every 100** at night, with fewer false alarms.

**Night hardly matters to thermal.** By day the normal camera and thermal find nearby
people about equally (83.9% vs 85.5%, difference [−0.6, +3.7]). Thermal at night
(84.2%) is almost as good as thermal by day. The normal camera is the one that loses
at night.

## 2. What if the person is not warmer than the background?

Thermal images show relative heat: warm things bright, cool things dark. On hot nights
the road can be as warm as a person, or warmer. For every labelled person I measured
how much they stand out: brightness inside the box minus the area around it. These are
8-bit image values with automatic gain, not degrees Celsius
([thermal_contrast.py](thermal_contrast.py)).

| Nearby people | At night: share | found | By day (sunny streets): share | found |
|---|---|---|---|---|
| Darker than surroundings | 0.6% (5) | 40% | **55% (1,051)** | **87%** |
| Warmer, low contrast | 2.5% (20) | 65% | 28% (531) | 85% |
| Warmer, medium contrast | 9.6% (76) | 83% | 13% (248) | 80% |
| Warmer, high contrast | 87% (692) | 85% | 4% (71) | 92% |

- On these nights almost every person was clearly warmer than the background.
- **Sunny days are the harder case for "heat contrast":** the hot road made more than
  half of the people look *darker* than their surroundings. The detector still found
  **87%** of them. It recognises the **shape** of a person, not only the heat.
- **Weak spot:** the few night cases with low or reversed contrast were found less
  often (65% and 40%), but there are only 25 of them, so this is a hint, not a
  measurement. Hot summer nights need their own test.

## What this means for the concept

1. **Thermal is the right core sensor for night.** It closes most of the night gap for
   pedestrians, without any thermal training.
2. **Shape matters more than raw heat.** A detector that learns shapes keeps working
   when people are not warmer than the road. Movement over several frames and radar
   can cover the remaining low-contrast cases.
3. **Next:** train the detector on thermal images (FLIR's 4,129 training pairs) and
   re-test. It should only get better. Then combine thermal and normal camera, and test
   on hot-night data.

## Limits (honest)

- The labels were drawn on the thermal images, so people who are invisible in the
  normal image are still labelled. That is the real-world point, but it also favours
  thermal slightly. Daytime results, where both cameras score the same, suggest this
  effect is small.
- The thermal/normal alignment is good but not pixel-perfect; this may cost the
  normal camera a little at IoU 0.5.
- The normal camera uses automatic exposure, so its night images are brighter than
  what a driver's eye sees.
- One region (California). Cyclists & motorbikes: too few at night to judge.
- Night/day is decided by image brightness, not by a timestamp.

## Reproduce

```bash
# chart: python eval/plot_thermal.py chart.png "Normal camera" flir/sub_validation_rgb.json det_rgb_night.json "Thermal camera" flir/sub_validation_thermal.json det_thermal_night.json
# aligned.zip from huggingface.co/datasets/jsonhash/FLIR_aligned (FLIR ADAS terms apply)
python eval/flir_prep.py align/ flir/
for m in thermal rgb; do for s in night daytime; do
  python eval/run_detections.py flir/sub_validation_$m.json align/JPEGImages det_${m}_$s.json --split $s --imgsz 640
done; done
python eval/score.py flir/sub_validation_thermal.json det_thermal_night.json --split night --near-px 43
python eval/score.py flir/sub_validation_rgb.json det_rgb_night.json --split night --near-px 43
python eval/thermal_contrast.py flir/sub_validation_thermal.json det_thermal_night.json align/JPEGImages --split night --min-h 43
```

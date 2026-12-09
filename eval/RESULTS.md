# Night Confidence: how well does the prototype see at night?

The demo videos show the idea. This test measures it, on real dashcam images that the
model has never seen, with ground-truth labels.

## Setup

- **Data:** BDD100K validation set (UC Berkeley, real dashcam images, 1280×720).
  2,000 random **night** images and 500 random **daytime** images (seed 7, list in
  `bdd100k_subset_files.txt`). No dataset images are stored in this repo.
- **Detector:** the same as the demo: YOLOv8s (COCO weights, no fine-tuning), 960 px,
  score ≥ 0.25.
- **Scoring:** a detection counts if it overlaps a labelled object of the same group
  by IoU ≥ 0.5. Groups: *people* (pedestrian, rider), *cyclists & motorbikes*
  (bicycle, motorcycle), *vehicles* (car, truck, bus).
- **"Nearby"** = labelled box at least 60 px tall. These are the road users that
  matter most for the driver in the next seconds. Far, tiny objects are also scored
  in AP50.
- Ranges in brackets are 95% bootstrap intervals (500 resamples of images).

## 1. Night really is the problem

![Day vs night](../docs/eval_day_vs_night.png)

| Group | Nearby found, day | Nearby found, night | AP50 day | AP50 night |
|---|---|---|---|---|
| People | 77% | **58%** | 0.61 | 0.45 |
| Cyclists & motorbikes | 60% | **28%** | 0.42 | 0.19 |
| Vehicles | 93% | **75%** | 0.73 | 0.52 |

At night the same detector misses **about 1 in 5 more nearby pedestrians**
(19 points, [+10, +27]) and **more than half of the nearby cyclists and motorbikes
it finds by day** (32 points, [+12, +57]). This is the gap Night Confidence is
built to close.

## 2. Brightening the image helps the driver, not the detector

The demo first ran detection on the *lifted* (brightened) frame. Measured at night:

| Group | Nearby found, original frame | Nearby found, lifted frame | Change |
|---|---|---|---|
| People | 58.3% | 56.8% | −1.5 pts [−3.4, +0.6]: no real change |
| Cyclists & motorbikes | 27.9% | 26.5% | −1.5 pts [−7.8, +5.3]: no real change |
| Vehicles | 74.9% | 65.3% | **−9.6 pts [−10.4, −8.6]** |

The lift does not help the model, and for vehicles it hurts. It also drops AP50 for
cyclists and motorbikes from 0.19 to 0.13. The model was trained on normal photos, and
contrast-stretching adds noise and halos around headlights.

**Fix (now in the demo):** detection runs on the original frame; the lift is only
for the picture the driver sees.

## 3. The billboard filter cost too much

The demo dropped any "person" whose box ends in the upper half of the frame, to
ignore faces on billboards. On real dashcam images:

| Group | Nearby found, no filter | With filter | Change |
|---|---|---|---|
| People | 58.3% | 46.1% | **−12.2 pts [−15.9, −8.7]** |
| Vehicles | 74.9% | 63.5% | **−11.4 pts [−12.5, −10.1]** |

Precision for people rose by only 1.7 points (75.7% → 77.4%). Real pedestrians
further down the road often stand above the middle line of a dashcam image.

**Fix (now in the demo):** the filter is off by default; `--ground 0.5` remains for
billboard-heavy city clips.

## Limits (honest)

- A general COCO model, not trained for night or for driving. These are baseline numbers.
- Normal camera images only; the concept's thermal camera and radar are not tested here.
- Cyclists & motorbikes: few labelled examples (159 at night, 120 by day), so wide ranges.
- The daytime set is smaller (500 images) than the night set (2,000).
- "Nearby = 60 px tall" is a simple cut-off, not a distance measurement.

## What this means for the concept

1. The problem is real and measurable: standard camera AI loses a large part of its
   vision at night, worst for the most vulnerable road users.
2. Making the image brighter is not enough. Closing the gap needs **better night
   sensing**: a detector trained on night data, and in the full concept a thermal
   camera and radar.
3. Next test: fine-tune on BDD100K night training images and re-run this exact test.

## Reproduce

```bash
python eval/make_subset.py samples.json subset.json img/        # samples.json from huggingface.co/datasets/dgural/bdd100k
python eval/run_detections.py subset.json img/ det_night_raw.json  --split night
python eval/run_detections.py subset.json img/ det_night_lift.json --split night --lift
python eval/run_detections.py subset.json img/ det_day_raw.json    --split daytime
python eval/score.py subset.json det_night_raw.json det_night_lift.json --split night
python eval/score.py subset.json det_night_raw.json --split night --ground
python eval/score.py subset.json det_day_raw.json --split daytime
```

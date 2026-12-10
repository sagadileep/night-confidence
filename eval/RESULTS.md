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

## 4. Training the detector on night images

Brightening could not close the gap, so I trained the detector itself on night images.

- **Training data:** about 1,740 BDD100K night images (plus about 190 for validation),
  **none of them in the 2,000-image test set**.
- **Training:** YOLOv8s from the same COCO weights, 960 px, Google Colab T4 GPU. It
  stopped early after 22 epochs (best at epoch 14), in about 25 minutes.
  [Notebook](finetune_night_colab.ipynb), [training curves](../docs/train_curves_night.png).
- **Test:** exactly the same as above, on the same 2,000 night test images. Re-running
  the original model in Colab gave the same numbers as before, so the two runs compare fairly.

![Before and after night training](../docs/eval_night_before_after.png)

| At night | Nearby found, original | Nearby found, night-trained | Change | AP50 |
|---|---|---|---|---|
| People | 58.3% | **67.4%** | **+9.1 pts [+5.6, +12.7]** | 0.45 → 0.54 |
| Cyclists & motorbikes | 27.9% | 35.3% | +7.4 pts [−2.5, +16.4]: likely, not certain | 0.19 → 0.25 |
| Vehicles | 74.9% | **89.9%** | **+15.0 pts [+13.8, +16.3]** | 0.52 → 0.73 |

**The price:**
- **More false alarms for people:** 0.14 per image instead of 0.09, and precision fell
  from 75.7% to 72.3% (−3.4 pts [−6.5, −0.4]).
- **Slightly worse by day**, checked on the 500 daytime images:

| By day | Original | Night-trained | Change |
|---|---|---|---|
| People | 77.3% | 76.3% | no real change [−4.3, +2.6] |
| Cyclists & motorbikes | 60.4% | 47.2% | **−13.2 pts [−22.8, −2.1]** |
| Vehicles | 93.3% | 89.7% | −3.6 pts [−4.8, −2.5] |

- **Animals are not tested.** BDD100K has no animal labels, and the model was trained
  without animals, so it has probably become worse at them.

**What it means:** training on night images closed about half of the day–night gap
for people (night 58% → 67%, day 77%) and most of it (about 80%) for vehicles. The same
model did *not* get better by day, which suggests it learned night conditions, not
only BDD's labelling style. The day drop and the extra false alarms are a real
trade-off. A car would switch to the night model only at night, or use one model
trained on day and night images together.

## 5. One model trained on day and night together

The night-only model got weaker by day. So I trained one model on a mix: about 1,930
night, 1,930 daytime and 780 dawn/dusk BDD100K images (none in the test sets), on a
Colab T4: 28 epochs, best at epoch 17, about 57 minutes
([notebook](finetune_daynight_colab.ipynb)).

![Three models compared](../docs/eval_three_models.png)

| Nearby found | Original | Night only | **Day + night** |
|---|---|---|---|
| People, night | 58.3% | 67.4% | **66.1%** |
| Cyclists & motorbikes, night | 27.9% | 35.3% | **36.8%** |
| Vehicles, night | 74.9% | 89.9% | **90.8%** |
| People, day | 77.3% | 76.3% | **80.9%** |
| Cyclists & motorbikes, day | 60.4% | 47.2% | **58.5%** |
| Vehicles, day | 93.3% | 89.7% | **94.1%** |

- **At night it is as good as the night-only model** (people: −1.3 pts [−3.8, +1.2],
  no real difference), and still clearly better than the original (+7.8 pts [+4.7, +10.7]).
- **People precision is back to the original level** at night (75.8% vs 75.7%), where
  the night-only model had fallen to 72.3%.
- **By day it no longer loses:** people +3.6 pts over the original [+0.5, +7.0];
  cyclists & motorbikes back to the original level (58.5% vs 60.4%, [−12.7, +11.7]).
- **The price:** more false alarms for *vehicles* (night 1.07 → 1.81 per image;
  day precision 86.4% → 81.1%). Part of this may be BDD100K's labelling (not every
  distant or parked car is boxed). For Night Confidence this matters less: the HUD
  frames people, cyclists and animals, not every car.

**Decision:** the day + night model is the best detector so far for the camera path.

## Limits (honest)

- Sections 1–3 use a general COCO model, not trained for night or for driving. These are baseline numbers.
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
3. Training on night images helps a lot (section 4): nearby pedestrians found at night
   rose from 58% to 67%, vehicles from 75% to 90%. The rest of the gap is where thermal
   cameras and radar come in.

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

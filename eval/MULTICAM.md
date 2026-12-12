# Thermal trained on two cameras (FLIR USA + ZUT Germany)

**Why:** the KAIST and ZUT tests showed the thermal model had learned the look of one camera (FLIR, 640×512):
on new cameras it found clearly fewer people. A product must work with whatever thermal camera the car has.

**Training** ([train_multicam_colab.ipynb](train_multicam_colab.ipynb), free Colab T4, 35 epochs):
YOLOv8s on the FLIR thermal training images (4,129) plus 4,119 frames from the two ZUT Hamburg drives
(320×240, day; every 2nd labelled frame). ZUT only labels people, so cars, bikes and trucks were added as
pseudo-labels from the previous thermal model (score ≥ 0.5) ([zut_make_train.py](zut_make_train.py)).
Kept out of training: the Berlin night drives (ZUT test) and the whole KAIST camera.

## Results

**1. A camera the model never saw (KAIST, Korea), 796 night frames, nearby people, ≤ 0.1 false alarms per frame:**

![KAIST: nearby people found](../docs/eval_kaist_multicam.png)

| | Darkest third | All night frames |
|---|---|---|
| Thermal, untrained | 58% | 41% |
| Thermal, FLIR-trained | 43% | 54% |
| Two thermal models combined | 60% | 55% |
| **Thermal, trained on two cameras** | **80%** | **74%** |

Training on two different thermal cameras made the model much better on a **third camera it had never seen**:
+20 points in the darkest scenes, +19 overall, and it beats combining the two older models. The lesson from the
KAIST test ("train on several cameras") is confirmed. (AP50 on all KAIST night frames: 0.50 → 0.80.)

**2. The German night drives (ZUT Berlin, never used in training), 110 min, 8,211 people:**

| | Old (FLIR only), 0.43 | New, 0.47 | Old, 0.5 | New, 0.55 |
|---|---|---|---|---|
| People found, single frame | 59% | 63% | 54% | 56% |
| People with a steady warning | 68% | **72%** | 63% | **64%** |
| False steady warnings per 10 min | 8.6 | **7.2** | 4.9 | **3.5** |

Better on both counts at matched settings, but only a modest step: the German training drives were daytime and held
only about 570 people. The city false warnings (posts, poles) are still the main open problem; on the motorway drive
the new model gives 0.8 false warnings per 10 min at 0.5.

**3. The original camera did not get worse (FLIR night test):** nearby people 93% → 93%, AP50 0.90 → 0.90;
two-wheelers 69% → 80% found.

Numbers: [results/kaist_multicam.json](results/kaist_multicam.json), [results/zut_old_vs_new.json](results/zut_old_vs_new.json),
[results/multicam_flir_night.json](results/multicam_flir_night.json), training curve [results/train_results_multicam.csv](results/train_results_multicam.csv).

## Limits
- The KAIST "unseen" camera is still one camera; nights there are mostly lit streets.
- The German gain is small because the German training data had few people; more labelled night people from more
  cameras is the next lever, together with a fix for poles and posts in the city.

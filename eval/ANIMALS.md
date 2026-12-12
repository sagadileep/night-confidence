# Animals at night: species, shape and outline

Deer and wild boar are the main danger on German country roads at night. This step
teaches the detector to find animals in night images, name the species, and outline the
animal's shape.

## Setup

- **Data:** two camera-trap datasets from LILA BC (CDLA-Permissive licence), via Hugging
  Face: Missouri Camera Traps (incl. European red deer, roe deer, wild boar, red fox,
  hare) and ENA24 (white-tailed deer, red and grey fox, dog, cat, rabbit ...). About
  9,600 photos after cleaning, **44% infrared night photos** in the test set.
- **Classes:** deer, wild boar, fox, hare, dog, cat, and "other animal" (so every animal is
  still learned as an animal).
- **Fair split:** camera traps shoot bursts of near-identical photos at the same spot.
  Photos are grouped by camera view, and whole views go to training or testing
  ([animals_prep.py](animals_prep.py)). The test views were never seen in training.
- **Training:** YOLOv8s, 640 px, 60 epochs on a Colab T4 (stopped at epoch 27 when the
  free GPU time ran out, continued from that checkpoint the next day).
- **Scoring** ([animals_eval.py](animals_eval.py)), at score ≥ 0.25 and IoU ≥ 0.5:
  *found* = a box of any animal class on the animal; *right species* = that box also has
  the right name.
- **Outline:** MobileSAM draws the animal's shape inside each confident box.

## Results at night (infrared photos, unseen camera views)

| Species | Animals | Camera views | Found | Right species | AP50 |
|---|---|---|---|---|---|
| Deer | 27 | 16 (all times) | **74%** | **70%** | 0.70 |
| Fox | 38 | 13 (all times) | **100%** | **97%** | 0.96 |
| Cat | 24 | 7 (all times) | 96% | 50% | 0.52 |
| Hare | 25 | 3 (all times) | 52% | 36% | 0.27 |
| Dog | 26 | 29 (all times) | 65% | 8% | 0.08 |
| Wild boar | 1 | 1 | not measurable | | |
| Other animals | 663 | | 88% | 88% | 0.87 |

By day: deer 80% found (5 animals), fox 100% (9), dog 96% found and 94% named right
(124), cat 80% (5), hare 33% (9). Full numbers: [results/animal_scores.json](results/animal_scores.json).

**What this shows:**
- At night the model finds **3 out of 4 deer and every fox**, and names them correctly almost
  every time it finds them.
- **Small or similar animals get confused:** at night cats are found but often called
  "other", and dogs are mostly named wrong (they look like foxes or coyotes in infrared).
  For a driver, "an animal is there" matters more than the exact name, and that is found
  far more often than the name is right.
- **Wild boar could not be tested:** almost all boar photos come from one or two camera
  spots, which ended up in training. More boar data is the biggest open need.

## The animal's shape

![Animal outlines at night](../docs/animal_outlines.jpg)

Outlines (amber) drawn by MobileSAM inside the detector's box. For clear animals the shape
follows legs, head and tail closely. **Failures shown honestly:** top right, a bright
daytime photo where the outline flooded the background; bottom right, a wild boar at the
edge that was not detected.

## Limits (honest)

- **Camera traps, not roads:** fixed cameras in forests, often close to the animal. On a
  road the animal is further away and the car moves.
- **Infrared camera photos, not thermal.** A thermal camera should make warm animals
  stand out more; that needs a thermal animal dataset.
- **Few camera views for some species** (hare 3, cat 7, boar 1): their numbers can move a
  lot with more data.
- Speed on the T4: about 3 ms per image, fast enough for real time.

## Next

- More wild boar and roe deer data, ideally thermal and from roads.
- "Approaching" warning: track each animal over video frames and warn when it moves towards
  the road or the car.

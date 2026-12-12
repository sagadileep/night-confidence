# The darkest scenes: does it hold where eyes fail?

Main rule of the project: the goal is full darkness. Most "night" test images are lit city
streets, so this test looks at the darkest scenes on their own.

## How dark is a scene?

For each BDD100K night test image: the share of pixels brighter than 80 (of 255) in the
road area (rows 25–85% of the image, so sky and bonnet are left out). Low share = little
street lighting. The 2,000 night images were split into thirds; the darkest third has
less than 3.8% lit pixels (checked by eye: dark roads with a few distant lights).

## Normal camera models, nearby road users found at night

| Nearby found | Darkest third | Middle third | Brightest third |
|---|---|---|---|
| **People**, original model | **49%** | 53% | 62% |
| People, night-trained | 56% | 62% | 71% |
| People, day + night model | 58% | 60% | 69% |
| **Vehicles**, original model | **67%** | 77% | 78% |
| Vehicles, night-trained | 89% | 89% | 91% |
| Vehicles, day + night model | 90% | 91% | 91% |
| *nearby people in this third* | *43* | *194* | *453* |

- **The darker it gets, the worse the normal camera sees people:** 62% → 53% → 49%.
- **Night training holds in the dark:** vehicles 67% → 89–90% in the darkest third.
  For people the gain is likely but not certain there: only 43 nearby people, range
  −5 to +18 points.
- **Adding day and dusk images did not make the darkest scenes worse** (58% vs 56% for
  people, no real difference). That passes the main rule.
- Fewer people walk on dark roads, so the darkest third has few examples.

## Thermal in full darkness

The FLIR thermal test scenes are all lit city streets at night, so there is no truly dark
road to test thermal on. What the data does show: thermal finds about as many nearby
pedestrians by day (85.5%) as at night (84.2%) ([THERMAL.md](THERMAL.md)), because it
measures heat, not light. So thermal should not drop in darkness the way the camera does.
That is physics plus indirect evidence; the KAIST test below measures it on darker roads.

## Thermal on darker roads: KAIST night drives (Korea)

To test thermal in the dark *and* on a camera it has never seen, I used the **KAIST
multispectral** test set: a thermal and a normal camera on a car, night drives in Korea,
796 night frames with the improved labels by Liu et al.
([kaist_prep.py](kaist_prep.py), [kaist_eval.py](kaist_eval.py)). The frames were split
into thirds by how lit the road is. Crowds and unsure people are ignore regions, as in the
official KAIST protocol.

![KAIST night: nearby people found](../docs/eval_kaist_dark.png)

**Nearby people found at the same calm false-alarm level (≤ 0.1 per frame):**

| Setup | Darkest third (166 people) | All night frames (774 people) |
|---|---|---|
| Normal camera (day + night model) | **20%** | 43% |
| Thermal, original model (never trained on thermal) | 58% | 41% |
| Thermal, FLIR-trained | 43% | 54% |
| **Thermal, both models combined** | **60%** | 55% |
| **Both thermal models + normal camera** | **62%** | **59%** |

At the standard score ≥ 0.25: the normal camera finds 52% → 30% → 16% from the brightest
to the darkest third; thermal (FLIR-trained) finds more than twice as many as the camera
in the darkest third (36% vs 16%, difference +10 to +30 points).

**What this shows:**
- **In the dark, the normal camera collapses** (about 1 in 5 nearby people), and thermal
  finds **3 times as many**. That is the core claim of Night Confidence, now measured on
  darker roads.
- **A new thermal camera is harder:** on KAIST the FLIR-trained model finds about 54%,
  far below its 93% on FLIR. It learned the look of FLIR's camera. In the darkest third
  it was even worse than the untrained model (43% vs 58%).
- **Combining two thermal models fixes most of that:** the untrained one knows general
  shapes, the FLIR-trained one knows thermal images. Together they keep the best of both
  (60% in the darkest third), and the normal camera adds a little more.
- **Lesson for the product:** train on many thermal cameras, and keep combining models and
  sensors. This is the "use every source" rule paying off.

**Honest notes:** KAIST's thermal images are low-resolution and low-contrast compared with
FLIR's; most KAIST nights are still lit Korean streets, so "darkest third" means the
darkest of these drives, not rural roads; the darkest frames come mostly from one drive
(set09), so other differences (route, background) can add to the darkness effect; the
false-alarm thresholds were chosen on the same frames, so they are slightly optimistic.

## Next

- Train the thermal detector on several thermal cameras (FLIR + KAIST training sets), so it
  does not depend on one camera's look.
- Truly rural dark roads with thermal and labels are still missing in public data.

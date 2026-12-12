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
That is physics plus indirect evidence, **not a measurement on dark roads yet.**

## Next

Test thermal vs camera on truly dark roads: the KAIST multispectral dataset (thermal and
normal camera on a car, day and night) or LLVIP (very dark scenes), with their labels.

# Test on another car. Rules, written before any detector has looked at its pictures (25 December 2026)

**Question:** does the system also find people at night from a different car, in a different country, with a different thermal camera, a different normal camera and a different radar? And in fog, which it has never seen?

**Data:** "Seeing Through Fog" (Ulm, northern Europe). Only the night moments on the dataset's own lists. The pictures stay on Dileep's laptop. Only counts are published. Nobody has looked at the test pictures by eye.

| | Moments | Recordings |
|---|---|---|
| **Learning part** (`train_clear_night`) | 1,343 | 175 |
| **Test part:** clear 1,265, light fog 417, dense fog 315, snow 2,440 | 4,437 | 595 |

No recording is in both parts. Left out: 2 moments that share a recording with the learning part, and 21 without a thermal picture.

**Frozen:** both thermal detectors and the normal camera detector stay exactly as they are. None of them has seen this dataset.

**Geometry:** the dataset gives no lens values for the thermal camera. They are measured on the learning part only (where the same person stands in both pictures), then fixed.

## Who is counted
- Class `Pedestrian`, at least half of the box inside the thermal picture, up to 60 m. Distance from the 3D label; without 3D label from the size (1.72 m).
- Groups, `DontCare`, cyclists and motorbikes (`RidableVehicle`): neither counted as people nor as false alarms.
- A find counts if box overlap is at least 0.3, as in all our tests.
- Every method is scored in the thermal picture, with the labels carried over from the normal camera's picture. The **normal camera alone** is scored in its own picture, so that carrying over cannot hurt it, for the same people.

## False alarms
- 1 false alarm in 10 pictures for every method, over the whole test part (one limit for all weathers, as in a real car). In addition per weather, each with its own limit.
- The labels were made mainly from the normal camera and the laser. People that only the thermal camera sees may have no label and then count as false alarms. This counts against thermal and joined. It is not corrected.

## Test 1: nothing learned here
Weights from the ten Korean drives, without radar (this radar gives other values) and without memory (single pictures). **Passed** if joined is at least 3 points better than the two thermal detectors together, over the whole test part.

## Test 2: set up for this car
Detectors still frozen. Only the few weights that join the sensors are learned on the learning part (clear nights only), now with this car's radar. Fog and snow are new for the weights. **Passed** if
1. joined is at least 3 points better than the best single way (thermal pair or normal camera alone) over the whole test part, and
2. it is not worse than the best single way in any weather by more than 1 point.

## Also reported, whatever comes out
- Joined without radar, without normal camera. Each distance band (0-15, 15-30, 30-60 m) and each weather.
- The alarm limit learned on the learning part, used unchanged on the test part: how many people, how many false alarms. This is what a real car would do.
- Range by drawing the recordings again (90 %).
- One try. Errors in our own code may be repaired; if a result was already seen, both results are reported.

**Not tested here:** memory, tracking and warning time, because these are single pictures.

## Added before any detector ran on these pictures
- Our own counting program was first tried on made-up data with a known answer. It showed that the thermal pair could fall to 0 % by ties (many finds with exactly the same strength), which would have let test 1 pass for free. Repaired: at equal strength the stronger single find comes first.
- "Best thermal pair" in test 2 means the better of two: as set up on the Korean drives, or set up again on the learning part of this car.

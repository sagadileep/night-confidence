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

## Changed after the detectors ran, before anything was counted (25 December 2026, 22:50)
Measuring the lens on the learning part showed that thermal and normal camera do **not take their pictures at the same moment**. Height and size of a person fit within a few pixels, but the place to the side is off by up to about 40 pixels: to the left when the car turns one way, to the right when it turns the other way, and also when people walk. With the old rule, correct finds would have been counted as misses. No find rate had been calculated yet, not even on the learning part. Changed:
- **Turning** is corrected from the recorded speed and steering angle, with one number measured on the learning part.
- **To the side, a find may be up to 1.2 degrees off** (about 0.6 m at 30 m), then the overlap must be at least 0.3 as before. Up and down nothing is allowed. The same 1.2 degrees apply to **every** method, also to the normal camera alone, and to joining a camera find with a thermal find.
- **Luck check:** the same finds are compared with the labels of another picture. This shows how many people would be "found" by accident with this allowance.

## First result, and a second version (25 December 2026, 23:00)
**First result on the test part:** test 1 passed (nothing learned: joined 51.0 %, thermal pair 39.6 %). **Test 2 failed:** normal camera alone 75.0 %, joined 69.7 %.

**Reason, found on the learning part only:** people standing close together were melted into one find when joining. The camera had 1,851 people one by one, after joining 1,581 were left.

**Second version (`join2.py`), developed on the learning part only:**
- One camera find belongs to at most one thermal find. Everybody stays an own find.
- New for the weights: how light and how rich in detail the normal picture is at that place. So the trust can move from one camera to the other.
- Each find is judged in the picture it was seen in (normal camera or thermal), with the same allowed error to the side.
- On the learning part, recordings held back: camera alone 66.1 %, everything together 73.4 %.

**Rules for the second test, written before its result:** version "everything" (both thermal detectors, normal camera, light, radar), weights from the learning part, one try on the test part. Same pass marks as test 2: at least 3 points better than the normal camera alone, and in no weather more than 1 point worse. In addition by place (city, outside) and for the darkest pictures (darkest third, limit from the learning part).
**This is weaker proof than a first try:** the test part had been counted once before. Nothing was chosen with it, but the repair was made because of its result.

**Result of the second test:** passed, 81.4 % against 75.0 %. Control added after seeing it: the same without the thermal camera, 81.0 %. [All numbers](RESULT.md)

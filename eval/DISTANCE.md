# How far ahead can it see? Detection by distance at night

On dark country roads, the question is not only *whether* a pedestrian is found, but
*how far away*, because the car must be able to stop in time.

## Method

- **Data:** the 311 FLIR ADAS night test frames (thermal and normal camera of the same
  moment), same as [THERMAL.md](THERMAL.md). The three setups: normal camera, thermal with
  the original model, thermal with the thermal-trained model.
- **Distance** from each labelled person's box height, with a pinhole camera model:
  distance = focal length × real height / box height. FLIR's thermal camera has a
  37° vertical field of view over 512 px, so the focal length is about 765 px.
  Assumed height 1.7 m. Only standing-shaped boxes (height ≥ 1.8 × width) are used, so
  that people cut off or hidden behind cars, who would look further away than they are,
  are left out ([distance.py](distance.py)).
- **Found** = detected with score ≥ 0.25 at IoU ≥ 0.5.

## Results

![Pedestrians found at night by distance](../docs/eval_distance_night.png)

| Estimated distance | People | Normal camera | Thermal, original | **Thermal, trained** | Thermal, trained, stricter (0.45)* |
|---|---|---|---|---|---|
| 0–20 m | 423 | 84% | 90% | **94%** | 90% |
| 20–40 m | 521 | **24%** | 73% | **91%** | 87% |
| 40–60 m | 94 | **3%** | 31% | **82%** | 67% |
| beyond 60 m | 6 | not enough labelled people to measure | | | |

\* the threshold with the same false alarms per frame as the original model (see THERMAL.md, section 3).

**The normal camera loses people very quickly with distance:** it finds most people within
20 m, but only 1 in 4 at 20–40 m and almost none beyond 40 m. The thermal-trained model
still finds **more than 8 in 10 at 40–60 m**.

## What this means on the road

Emergency stopping distance (German driving-school rule of thumb: reaction distance
(v/10)×3 m plus emergency braking (v/10)²/2 m; real values depend on the driver, the car
and the road):

| Speed | Stopping distance | Normal camera reliable to about 20 m | Thermal, trained, reliable to about 60 m |
|---|---|---|---|
| 40 km/h | 20 m | just enough | yes |
| 50 km/h | 27.5 m | **no** | yes |
| 70 km/h | 45.5 m | **no** | yes |
| 80 km/h | 56 m | **no** | yes, just |
| 100 km/h | 80 m | **no** | not measured (no labelled people beyond 60 m) |

("Reliable" here = at least about 80% of pedestrians found in that distance band.)

- At **70–80 km/h**, finding a pedestrian at 60 m instead of 20 m gives the driver about
  **2 more seconds** to react (40 m at 20–22 m/s).
- On a **100 km/h** country road the car needs to see pedestrians **80 m or more** ahead.
  This test set cannot answer that: it has almost no labelled people that far away.

## Limits (honest)

- Distance is estimated from box size, not measured. Real people are 1.5–1.9 m tall, so a
  single estimate can be off by about ±15%; children look further away than they are.
- City and suburban streets in California, not German country roads.
- An older driver often needs more than the 1 s reaction time in the rule of thumb, which
  makes the stopping distance longer and long range even more important.
- Only pedestrians; animals are not labelled in this dataset.

## Next

Find thermal data with people and animals **80–150 m** away (highway or rural driving) to
test the 100 km/h case, which matters most for country roads.

## Reproduce

```bash
python eval/distance.py "Normal camera" flir/sub_validation_rgb.json det_rgb_night.json \
    "Thermal, original model" flir/sub_validation_thermal.json det_thermal_night.json \
    "Thermal, trained on thermal" flir/sub_validation_thermal.json det_thermal_ft_night.json \
    --split night --plot docs/eval_distance_night.png
```

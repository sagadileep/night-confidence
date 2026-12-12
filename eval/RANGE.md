# Warning distance at 100–120 km/h

Main rule of the project: full darkness, where the eyes alone are not enough. On fast country roads
and motorways the question is not only *whether* the car finds a person or an animal, but *how early*.

## 1. How far ahead must the warning come?

`distance = speed × (system time + driver reaction) + speed² / (2 × braking)`
(script: [alarm_distance.py](alarm_distance.py), numbers: [results/alarm_distance.json](results/alarm_distance.json))

- System time 0.3 s: confirm the object over a few frames and show it.
- Driver reaction 2.5 s: the value road designers use for stopping sight distance so that most
  drivers, older drivers included, are covered. 1.5 s is an alert driver who expects something.
- Braking 3.4 m/s²: firm but calm braking that also works on a wet road (the road-design value).
  6 m/s² is hard braking on a wet road, 8 m/s² full ABS braking on a dry road.

| Speed | **Target:** older driver, calm stop (2.5 s, 3.4 m/s²) | Older driver, hard braking, wet (2.5 s, 6 m/s²) | Alert driver, full braking, dry (1.5 s, 8 m/s²) |
|---|---|---|---|
| 50 km/h | 67 m | 55 m | 37 m |
| 80 km/h | 135 m | 103 m | 71 m |
| 100 km/h | **191 m** | 142 m | 98 m |
| 110 km/h | 223 m | 163 m | 113 m |
| 120 km/h | **257 m** | 186 m | 129 m |
| 130 km/h | 293 m | 210 m | 147 m |

**Goal: find the hazard about 250 m ahead at 120 km/h, about 190 m at 100 km/h.**
The project's audience is older drivers, so the target is the first column: the warning must come
early enough for a calm stop, not a panic stop. The hard-braking column is the absolute minimum.

Today's measured range is about 60 m (thermal, [DISTANCE.md](DISTANCE.md)): no labelled people
further away exist in the test data. So the gap is about 4×.

## 2. How many pixels does a person need?

Distance needs to be turned into pixels, because what limits range is how big the person is
in the image. Script: [range_test.py](range_test.py) and [range_score.py](range_score.py).

**Method.** The 311 FLIR night thermal frames were shrunk by 1, 1.5, 2, 3, 4 and 6× and placed in the
middle of a frame of the original size, so every person looks up to 6× further away to the same
camera. That gives 6,186 people from 5 to 200+ pixels tall. One frame at a time, a person counts as
found with a detection at IoU ≥ 0.3. Each setup runs at the score threshold that keeps false alarms
at ≤ 0.1 per frame (calm HUD).

![People found by height in pixels](../docs/eval_range_pixels.png)

| Person height in the image | Untrained, 640 input | Thermal-trained, 640 input | Thermal-trained, **1280 input** |
|---|---|---|---|
| 5–7 px | 0% | 0% | 1% |
| 7–10 px | 0% | 1% | 6% |
| 10–14 px | 3% | 10% | 23% |
| 14–20 px | 11% | 32% | **51%** |
| 20–28 px | 29% | 60% | **74%** |
| 28–40 px | 52% | 76% | 81% |
| 40+ px | 81% | 89% | 84% |

(numbers: [results/range_pixels.json](results/range_pixels.json))

- **Rule of thumb: about 20 px tall for 3 in 4 people found in a single frame, about 14 px for 1 in 2.**
- **Free gain in software:** running the same thermal model on the image enlarged to 1280 px raises
  small people (14–20 px) from 32% to 51%. It costs about 4× more computing per frame, and is slightly
  worse on large people (89% → 84%), so a real system would run both and combine them.
- Below 10 px almost nothing is found.

## 3. Which thermal camera reaches 250 m?

Range = focal length in pixels × 1.7 m ÷ pixels needed. Focal length depends on the resolution and
the lens's horizontal field of view.

| Thermal camera | View across | Range at 20 px (≈ 3 in 4 per frame) | Range at 14 px (≈ 1 in 2 per frame) | View width 250 m ahead |
|---|---|---|---|---|
| 640×512, 45° (the FLIR test camera) | wide | 65 m | 94 m | 207 m |
| 640×512, 24° | medium | 128 m | 183 m | 106 m |
| 640×512, 18° | narrow | 172 m | 245 m | 79 m |
| **640×512, 12°** | tele | **258 m** | 370 m | 52 m |
| **1280×1024, 24°** | medium | **256 m** | 365 m | 106 m |
| 1280×1024, 18° | narrow | 343 m | 490 m | 79 m |

The first row matches the measured result (82% at 40–60 m), which supports the method.

**What this means for the design:**
- **One wide 640×512 thermal camera cannot do 120 km/h.** It reaches about 65–95 m: enough for about
  50–60 km/h with a calm stop.
- **Option A: two thermal views.** The wide one for near range and curves, plus a 12° tele view for far
  ahead (about 250 m). A tele view only covers about 50 m across at 250 m, so on curves it must be
  pointed along the road, using the map and GPS (the project's "use every source" rule).
- **Option B: one 1280×1024 thermal camera with a 24° lens.** About 250 m, and 106 m across at that distance,
  so gentle motorway curves stay in view. Fewer parts, but the sensor costs more.
- **Radar** already looks 200 m+ ahead in many cars and sees cars well, but people and deer only weakly.
  It can tell thermal *where* to look first, and give the exact distance and closing speed.
- **Several frames help:** see section 4, where a steady warning (3 of 5 frames) comes at a median of 231 m.

## 4. Simulated approach at 120 km/h: when does a steady warning come?

No public thermal driving video shows people 250 m away, so the approach was built from real frames
([approach_sim.py](approach_sim.py), [approach_score.py](approach_score.py)).

**Method.** 48 FLIR night thermal frames, each with a clearly visible standing person (at least 80 px tall),
spread over the whole night test set. For each, a drive towards the person at 120 km/h is imitated
with a 640×512 thermal camera and a 12° tele lens: from 250 m until the person reaches their real size in
the source frame (about 40–65 m), 15 frames per second, 2.2 m apart. Every frame is the real frame shrunk to
the right size. The sensor noise that shrinking removes is measured and added back, so far people are as
noisy as in a real image. A frame *sees* the person at the calm threshold from section 2 (≤ 0.1 false alarms
per frame), IoU ≥ 0.3.

- **Steady warning** = the person was seen in 3 of the last 5 frames (a third of a second). This is the
  "confirm over several frames" rule: one lucky or unlucky frame no longer switches the warning.

![Share of people with a steady warning, by distance](../docs/eval_approach_120kmh.png)

| | Thermal-trained, 640 input | Thermal-trained, **1280 input** |
|---|---|---|
| First sighting (median) | 237 m | 247 m |
| **Steady warning (median)** | 216 m | **231 m** |
| Steady warning at 240 m or more | 29% | 46% |
| at 190 m or more (calm stop at 100 km/h) | 54% | **77%** |
| at 150 m or more | 75% | 90% |
| at 100 m or more | 90% | 96% |
| Never steady | 1 of 48 | 2 of 48 |
| Warning stays on after it starts | 99% of frames | 99% of frames |

(numbers per person: [results/approach_120kmh.json](results/approach_120kmh.json))

- **With a tele thermal view and the 1280 input, 3 in 4 people get a steady warning by 190 m and 9 in 10
  by 150 m, at 120 km/h.** At 120 km/h the hard-braking minimum is 186 m, and a calm stop needs 257 m.
  So 100 km/h with a calm stop is close; 120 km/h is mostly in reach for hard braking, not yet for a calm stop.
- Several frames help more than the single-frame numbers suggest: a person 20 px tall (about 250 m) is
  found 3 times in 4 in one frame, so 3 hits in 5 frames come quickly.
- Once on, the warning hardly ever drops out (99%).
- The test starts at 250 m, so warnings further away cannot show up here.

**Limits of the simulation (important):** the far scene is the source frame shrunk inside a plain grey border,
so there are fewer warm objects that could cause false alarms than on a real road, and the false-alarm rate of
the confirmed warning could not be measured here. The person stands still on a straight road; no rain, fog or
warm-night contrast loss. Real thermal driving video (for example the ZUT FIR ADAS set) is the check that
comes next.

## Honest limits

- Shrinking imitates distance for the same camera. It does not imitate air, rain or fog absorbing heat
  over 250 m, or warm summer nights where people and road are closer in temperature. Real long-range
  results would be somewhat worse.
- People only. Deer are shorter than people (about 1–1.2 m with the head up) but longer side-on;
  their range needs its own test.
- The pixel rule comes from one camera (FLIR, 640×512). A sharper sensor may need fewer pixels.
- Stopping distances use standard road-design values, not a study with older drivers.

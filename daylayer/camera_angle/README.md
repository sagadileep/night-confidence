# How wide should the heat camera look? (2 January 2027)

![Result](camera_angle.png)

**Answer:** with 640 points across about **30 degrees** (28 to 32 is nearly as good), with 1,280 points about **46 degrees** (42 is within 0.3 points).

| Found in time, of 100 approaches, mean of four mixes of people and 70, 80, 100 km/h | |
|---|---|
| 640 points, 24 degrees | 75 |
| **640 points, 30 degrees** | **78** |
| 640 points, 42 degrees | 60 |
| **1,280 points, 42 degrees** | **86** |
| More is not possible, the road hides the person | 87 |

Why not 24 degrees: it is better at 100 km/h (people along the road 76 against 69), but at 70 km/h it finds only 34 of 100 crossing cyclists in time, 30 degrees finds 67.

**How:** the 925 real night pedestrian crash sites of our sight study, with their real curves, hills and trees. At each distance: is the person in sight, is he inside the picture, and how often did our detectors find a person at that distance in the exam. In time = found twice in a row at 3 looks a second before the stopping distance (1.5 s reaction, 7 m/s2). Window in front of the camera: assumed to cost 8 % of the distance; 0 and 16 % also counted. `angle.py` writes `result.json`.

**Limits:**
- A calculation, not a new exam. The exam curve comes from six recordings of people on foot, the sharper camera is scaled from it and was never tested.
- It fits the exam at 50, 80 and 100 km/h, at 120 km/h it is too friendly, so 120 is left out.
- Who crosses how often is not known exactly, so four mixes were counted. For a person coming from the field we only know whether the roadside is in sight, not the field.
- One heat camera alone, no help from radar and normal camera.
- Running deer (10 m/s across) stay a gap: at 100 km/h 8 of 100 with 640 points at 30 degrees, 47 with 1,280 points at 42 degrees.
- The pictures of the exam are LYNRED's (research only), only numbers are shown here.

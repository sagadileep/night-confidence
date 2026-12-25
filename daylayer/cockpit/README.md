# The whole system on one screen (25 December 2026)

Film: [Night_Confidence_Cockpit.mp4](../../Night_Confidence_Cockpit.mp4) (77 s). Idea by Saga Dileep Sai: the driver's view in the middle, every system working around it with its readings. Four real night drives: rain, snow, snow at a crossing, dry.

| Window | What it shows | Real or simulated |
|---|---|---|
| Middle | Tonight's picture, brightened, people coloured by how many seconds away they are | Real picture, calculated afterwards |
| Normal camera, thermal camera | The recorded pictures and how strongly the detector reacts | Real |
| Radar | Every echo, moving ones coloured, own speed, speed of the person towards or away from us | Real |
| Memory, from above | Dot: seen now. Ring: remembered | Real result of the system, smoothed for the display |
| Danger colour | Seconds until we reach the person at our speed | Real; the limits are an example setting |
| Driver's eyes | Cue, look, quiet | **Simulated** |
| Night comfort | Brightness of the picture, kept below 25 % | Brightness of the picture, not measured light |
| Wipers | One camera is wiped, the others take over | **Simulated**, see [wiper](../wiper/README.md) |
| Who sees the person | Each sensor against its own alarm limit, and the joined decision | Real |

**Distance check** (`check.py`, against the labels): the shown distance is typically 0.2 to 0.6 m off while the person is seen (172 moments, largest 1.9 m). Beside the car, remembered: 0.2 to 2.0 m (31 moments, largest 3.4 m). Four chosen scenes, not a fair count.

**Found on the way:** the display joins finds to people by direction and smooths the distance. This holds the place beside the car better here than the memory used in the tests so far. It has to be tested on all drives before it replaces it.

Run: `readings.py` (needs the paths of the workspace), then `film.py`.

---
# The same screen at speed (25 December 2026)

Film: [Night_Confidence_Cockpit_Fast.mp4](../../Night_Confidence_Cockpit_Fast.mp4) (76 s). Four real night drives at 25 to 70 km/h: heavy rain, dry fast road, heavy snow, light rain. `readings_fast.py`, `fast.py`, `check_fast.py`.

**New on the screen**
- **Stop line** on the road and on the map: here we would stand if we braked now. 1 s to react, then braking with an assumed grip (dry 7, wet 5, snow 2.5 m/s²).
- **Every moving vehicle with distance and speed**, from the radar, also when both cameras are almost blind. Slow or parked ones only if the camera sees them.
- Time gap to the vehicle ahead, when a person was first found, and whether the normal camera alone found them.

**Checked against the labels** (`fast_check.json`), typical errors, four chosen drives, not a fair count:

| | Heavy rain | Dry | Heavy snow | Light rain |
|---|---|---|---|---|
| Vehicle speed | 0.4 km/h | 1.6 km/h | 2.1 km/h | 0.4 km/h |
| Vehicle distance (to the middle of the vehicle) | 1.6 m | 1.8 m | 2.0 m | 1.4 m |
| Person distance | 1.9 m | 1.7 m | nobody | 2.5 m |

In the heavy rain the person was found when 62 m away or more (the labels begin there); from 58 km/h we need 42 m to stop. The normal camera alone never found this person.

**Errors found and corrected on the way**
- In thick snow the radar saw mostly other cars and got our own speed wrong. The car's own speed now supports it, as every car knows it from its wheels.
- People looked about 4 pixels too tall in the heat picture, so far people seemed too near. Measured on nine other drives and corrected.
- At speed, distance to a person on foot now also comes from the car's own movement (the direction changes while we drive).

**Read with care**
- **The first second is rough:** the first guess for the person in the rain was about 42 m instead of 62 m. Shown with "~". Too near, not too far.
- Vehicles in heavy snow: 193 of 358 labelled moments were found, and there were groups without a label.
- These corrections are for this film. The tests on the other pages do not contain them yet.

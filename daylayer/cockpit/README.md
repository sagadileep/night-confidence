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

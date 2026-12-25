# Version 11: rain, headlights, radar

Night rain in Hamilton, Canada, with camera, thermal camera, laser and radar (CMHT Autonomous Dataset, McMaster University, CC0: free to use and to show).
No daytime recording of these streets exists, so the driver's picture is tonight's own picture, with the headlights dimmed and the dark parts lifted.

## One street (chosen, not a fair count)
| | |
|---|---|
| Cyclist beside the road, 75 pictures | thermal camera found somebody there in 70, normal camera in 18 |
| First found | thermal: about 50 m. Normal camera steadily: about 18 m |
| Oncoming car, hidden in its own headlights | radar has it from 105 m, with its speed |

## The radar, measured on the labels of all drives (`meas2.py`)
| | Night rain (3 drives) | Dry dusk (1 drive) |
|---|---|---|
| Labelled cars up to 40 m with at least 2 echoes | 95 % of 1,365 | 98 % of 475 |
| The same by luck (box moved 4 to 6 m sideways) | 30 % | 36 % |
| Labelled people up to 20 m | 77 % of 57, luck 3 % | only 3 labels |
| Speed error, half within (cars closing in faster than 7 km/h) | 0.6 km/h (584) | 0.8 km/h (287) |
| 90 % within | 1.8 km/h | 2.8 km/h |

## Read with care
- Labelled moments are neighbours in time, not 1,365 different cars. The people are about 10 different persons.
- The labels come from the laser, so far or hidden objects are often not labelled. False alarms of the radar were not counted.
- `RULES2.md` planned an exam on labelled people here. There are too few of them for a strong exam. It will still be done with run rain2 and reported as a weak test.
- The dataset gives no camera positions. They were recovered from its labels (`cal.py`, typically 0.05 to 0.25 pixels), the thermal tilt at night (1.4 degrees) from people seen by both cameras.
- Calculated afterwards, not live. Pictures between the recorded ones are calculated.

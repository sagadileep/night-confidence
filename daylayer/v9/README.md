# Day view version 9: the thermal camera

A dark road in Seoul, recorded on 1 September 2021 with a normal camera, a thermal camera and a laser scanner. The same road was recorded on the afternoon of 4 September.
Two people stand beside the road. The film made from it is not in this repository, because the STheReO recordings carry no clear permission to publish pictures.

## What happened on this road (83 pictures, 8.6 seconds)
| | Pictures in which the two people were found |
|---|---|
| Normal camera | 0 of 83 (also 0 after brightening) |
| Thermal camera, our own detector | 68 of 83, the first one about 65 m away |

This is one chosen road. The fair count is below.

## The fair count: 10 other night drives, 377 labelled people (DSERT-RoLL)
> **Correction, 25 December 2026:** 35 of the 377 people on these ten drives are not in the thermal picture, 25 of them in no camera picture. They were counted as missed, so the percentages here are too low for every detector. Corrected numbers: [joined/README.md](../joined/README.md).

Each detector may give the same number of false alarms, 1 in 10 pictures. Ranges in brackets: 95 %, resampling whole drives.

| | People | Normal camera | Brightened | Thermal | Both together |
|---|---|---|---|---|---|
| All, up to 60 m | 377 | 37 % [9-63] | 44 % [18-68] | **63 % [37-78]** | 63 % |
| Up to 15 m | 44 | 34 % | 34 % | 30 % | 34 % |
| 15 to 30 m | 132 | 58 % | 62 % | 67 % | 64 % |
| 30 to 60 m | 201 | 24 % [7-46] | 34 % [17-54] | **68 % [42-80]** | 68 % |
| Rain (3 drives) | 55 | 0 % | 0 % | 4 % | 2 % |

**Read with care**
- Only 10 drives, so the ranges are wide.
- Far away, thermal helps a lot. Close by it did not help here. Adding the normal camera to thermal gave nothing extra.
- In the rain both fail. In the pictures we looked at, people are visible to the thermal camera and our detector misses them.
- Rules were written first. Changes made later (drive selection, one overlooked daytime drive, the "together" and "rain" rows) are listed in [night_count/RULES.md](night_count/RULES.md).

## How it works
1. **Place both drives on one map** with the laser (`p1.py`, `p2.py`, `p3.py`): typical fit 1.4 to 2 cm.
2. **Find the tilt between the thermal and the colour camera** (`cal.py`, `cal2.py`). The calibration file lists none; we measured about 3 degrees. Without it, the people float a metre above the pavement.
3. **Clean the day pictures** and give every pixel a distance (`day1.py` to `day4.py`).
4. **Find people by warmth** (`ppl9.py`): the picture is scaled by temperature, not stretched. With stretching, the detector found the pair only from about 16 m. This choice was made on this road.
5. **Remember and colour them** (`comp9.py`): yellow to red while they could still step in front of the car at walking speed, calm afterwards.
6. **Draw the view** (`view9.py`, `w.c`): one day picture at a time with a short soft handover. Sharper than the five cameras of version 8.

## Limits
- Calculated afterwards, not live.
- Distance comes from how tall a person looks. Far away it can be off by several metres. The dataset's laser pictures smear moving people, so they were not used for this.
- The two people stand still, so this road does not test the memory of moving people.
- Paths in the scripts are those of the original workspace.

Data: STheReO (SNU and KAIST), DSERT-RoLL (KAIST). No pictures from either are included here.

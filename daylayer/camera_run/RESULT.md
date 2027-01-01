# Heat camera against normal camera on the same night pictures: not passed (2 January 2027)
Rules, written before: [RULES.md](RULES.md). Count: `camera_count.py`. 1,889 night pictures, people found in 100.

| | ours, own labels | best normal, own labels | ours, same 4,918 people | best normal, same people | mark | |
|---|---|---|---|---|---|---|
| 1 false find in 100 pictures | 32.9 | 33.9 | 36.2 | 35.2 | 20 more | **failed** |
| 1 in 10 | 55.6 | 50.3 | 59.8 | 51.5 | 10 more | **failed** |

Best normal one: `yolo11l`, `yolo11x` and our night-taught one joined. Range of the gain (5 to 95 %), own labels: -5.4 to 4.2 and 1.7 to 8.8; same people: -3.6 to 6.6 and 4.4 to 12.1. The low shares come from crowds and very small people: 2,247 of the 4,918 are under 25 points tall in the heat picture.
By size at the strict limit: for near people (over 70 points) the normal camera is clearly better (88 against 66), at 16 to 40 points ours is a little better.

## Why: a look afterwards, without marks (`camera_dark.py`)
How bright is the person's place in the normal picture? The steps are the ones from the light spot test of 30 December.

| Brightness of the place | people | strict: ours / best normal | 1 in 10: ours / best normal |
|---|---|---|---|
| below 15 (dark) | **0** | | |
| 15 to 30 | 18 | too few | too few |
| 30 to 60 | 700 | **32 / 17** (+10 to +19) | **54 / 33** (+15 to +27) |
| above 60 (lit) | 4,200 | 37 / 38 (-4 to +1) | 61 / 55 (+3 to +9) |

**In lit streets a normal camera is as good as our heat camera. Where it gets darker, ours finds nearly twice as many.** There is nobody in real darkness in these pictures, so they can not show what the system is for. This fits the decision of 1 January: no light in lit streets, the system is for dark roads.

**What follows:** a comparison on a dark road is needed, heat and normal camera together. The page shows this result, with the failed mark.

# Day view version 8: San Francisco, night and day

One street, driven twice on the same day: about 7 pm in daylight and about 10 pm in the dark (PandaSet drives 012 and 063).
Film: [Night_Confidence_San_Francisco.mp4](../../Night_Confidence_San_Francisco.mp4).

## How it works
1. **Align** the two drives with their laser points (`align.py`): 94 % of the points land within 15 cm of each other.
2. **Correct the cameras** (`calib3.py`, `calib4.py`): the stored positions of the daytime cameras were up to about half a metre off along the road.
   After the correction, road markings seen by two cameras agree (match score 0.80, before 0.21).
3. **Clean the day** (`prep.py`): that day's cars and people are cut out. Depth Anything V2 gives the shapes, the laser gives the distances
   (`depth.py`, typical difference from the laser points used 2 %; this is a fit, not an independent test).
4. **Draw the street** from the driver's position (`view.py`, `warp.c`, `street.py`): 5 daytime cameras, nearest surface wins,
   colours blended slowly, details taken from the best picture.
5. **Put tonight on top** (`people.py`, `cars.py`, `comp.py`): people found in tonight's **front camera only**, close vehicles also from the front-left and front-right cameras.
6. **Remember** (`mem.py`): distance comes from the laser points inside each outline. When the front camera loses someone, he stays as a dashed ghost
   until he can no longer reach the car.
7. **Check** (`truth.py`): the guess is compared with the dataset's true position, which the memory never sees.

## Memory check on this drive
| After the front camera lost the person | People | Memory off by (median) | Largest | Keeping the last seen place |
|---|---|---|---|---|
| 0.5 s | 12 | 0.31 m | 0.96 m | 0.74 m |
| 1.0 s | 10 | 0.45 m | 1.19 m | 1.33 m |
| 1.5 s | 7 | 0.55 m | 1.50 m | 2.04 m |
| 2.0 s | 2 | 0.68 m | 0.72 m | 2.65 m |

Everybody was inside the marked area at these times. **Read this with care:** one drive, few people, and one setting was changed after looking at this drive.
The memory first assumed the rough distances of a stereo camera and was worse than keeping the last place (2.14 m against 1.39 m after 1 s).
It now uses the accuracy the laser really has (0.2 m). It still has to be tested on drives it has never seen. 6 of the 22 tracks could not be matched to one labelled person and are not in the table.

## Limits
- Calculated afterwards, many seconds per picture, not live. The driver's eyes are simulated.
- Lamp posts, trees and the parking area at the sides are partly bent or smeared. Where a daytime car hid the road, the gap is filled with a guess.
- The dataset's own boxes helped to remove that day's cars and people. A real system would need its own cleaning step.
- The daytime pictures are only three hours older than the night. Weeks or months would be harder.

Run order: `getall.py 063 012`, `align.py 063 012`, `prep.py 012 0` and `1`, `calib3.py`, `calib4.py`, `depth.py 012`, `people.py`, `people.py front_left_camera front_right_camera right_camera`, `cars.py`, `mem.py`,
`street.py 0 1`, `street2.py 0 1`, `film.py make SCENE 0 1`. Paths are those of the original workspace. Needs `dav2s.onnx`, `lama.onnx`, `yolo11l-seg.pt` and the memory code in `../memory_test`.

Data: PandaSet by Scale AI and Hesai, CC BY 4.0 plus its dataset terms (unofficial copy at huggingface.co/datasets/georghess/pandaset). Pictures are modified; heads and plates are blurred.

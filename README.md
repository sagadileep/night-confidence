# Night Confidence

**A driver-assistance research prototype that shows the night road as it looks by day, and remembers the people the camera can no longer see.**

Author: Saga Dileep Sai, M.Sc. Robotic Systems Engineering, RWTH Aachen · Independent project, not affiliated with any car maker

`Status: research prototype, runs offline, not for use on the road` · [Project diary](DIARY.md) · [Literature review](LITERATURE.md)

[![San Francisco at night, then the same street through Night Confidence](docs/san_francisco.gif)](Night_Confidence_San_Francisco.mp4)

*A real street in San Francisco. First tonight's cameras, then Night Confidence: the street as it looked by day, with tonight's people and cars in it. Dashed figures are people the front camera has already lost.*

**[Watch the full film (39 s)](Night_Confidence_San_Francisco.mp4)** · [How it was made and checked](daylayer/v8/README.md)

[![Rain at night: the joined system finds a person the normal camera hardly shows, and remembers them beside the car](docs/joined.gif)](Night_Confidence_Joined.mp4)

*Everything joined, on a real recording from Korea. Thermal camera, normal camera, radar and memory work as one system. The person crossing in the rain is hardly visible in the normal camera.*

**[Watch the joined film (48 s)](Night_Confidence_Joined.mp4)** · [How it was measured](daylayer/joined/README.md)

[![Rain at night: the thermal camera finds a cyclist, the radar finds the car behind the headlights](docs/rain_and_radar.gif)](Night_Confidence_Rain_and_Radar.mp4)

*Night rain in Hamilton, Canada. The headlights of an oncoming car blind the normal camera. The thermal camera finds the cyclist from about 50 m, the radar hears the hidden car from 105 m and measures its speed.*

**[Watch the rain film (58 s)](Night_Confidence_Rain_and_Radar.mp4)** · [How it was made and measured](daylayer/v11/README.md)

## The problem

At night a driver sees about as far as the headlights reach. A normal camera struggles too: in our tests the same detector found 77% of nearby pedestrians by day and 58% at night. And a front camera forgets a person as soon as they leave its picture, even when they are still right beside the car.

## The approach

![What the driver sees: missed, seen, lost by the camera, no conflict possible](docs/figures/driver_view.svg)

*Drawing of the idea.*

| Module | What it does | Status |
|---|---|---|
| **Day-view synthesis** | Takes daytime photos of the same road and warps them to what the driver would see right now. Tonight's real people and vehicles stay on top. | Works offline on two recorded streets |
| **Hazard perception** | Finds, outlines and tracks people, cyclists, vehicles and animals. | Measured on public datasets |
| **Temporary hazard memory** | Keeps a person as a "ghost" after the camera loses them, and deletes them once they can no longer reach the car. | Works offline, passed a test on 50 unseen drives; weak in the dark |
| **Time-to-conflict colours** | Yellow, then red, like a parking sensor. Each driver chooses when yellow and red start; red has a fixed safety minimum. | Works offline |
| **Gaze-aware alerts** | If the driver has not looked at a hazard, a cue guides the eyes there. Once it is seen, the alert goes quiet, but only if the danger has not grown. | Logic works, eyes are simulated |
| **Night-comfort rendering** | Dims and warms the day view, so it does not dazzle eyes that are used to the dark. | Works, not measured on a real display |

![System architecture](docs/figures/architecture.svg)

## Progress

![Progress](docs/figures/progress.svg)

**In work now**

- Finding people in the dark earlier, with a thermal camera, so the memory has somebody to remember
- Telling people apart who walk in groups
- Cleaner posts, trees and pavement at the sides of the day view
- More streets: four more San Francisco streets were driven by day and by night

**Next**

- A full film on a dark country road
- Real-time speed
- A real eye tracker
- A study with drivers

Every step, including the ones that failed, is in the [project diary](DIARY.md).

## Results so far

### Hazard memory: where is the person after the camera loses them?

![Exam: position error over time, and people remembered by day and in the dark](docs/figures/memory_exam.png)

We tested this like an exam. The memory was improved on 53 practice drives, then fixed, and only then scored once on **50 drives it had never seen**. The rules were saved before.

- **One second after losing a person, the guess is typically 0.22 m off.** Keeping the last seen place gives 1.07 m (105 people).
- All 105 people were inside the marked area, which is about 4 m² large.
- A simple rule, "he keeps walking straight on", is just as close (0.23 m). What the memory adds is the marked area and a clear rule for when to forget.
- **The weak point is seeing people in the first place.** By day 83 of 112 people nearby were remembered, in the dark only 6 of 24. Only 3 of the 105 people above were in the dark. This is why the thermal camera was added next.
- **Thermal camera added (22 December).** On a dark road in Seoul the normal camera found two people in 0 of 83 pictures, the thermal camera in 68, from about 65 m. On ten other night drives it found 63% of people up to 60 m, the normal camera 37%. In rain both failed at first ([v9](daylayer/v9/README.md)).
- **Rain learned (23 December).** After training with rain, the thermal camera finds 60% of people in night rain (before: 4%) and still 76% on dry nights (as before; test repaired on 25 December, see [details](daylayer/thermal_rain/README2.md)), with the old and the new detector together. Only three rain drives, so this needs new ones ([rain](daylayer/thermal_rain/README.md)).
- **Everything joined (25 December).** Thermal camera, normal camera, radar and memory together find 86% of people on ten night drives, the best part alone 81%. In rain 80% (only 45 labelled moments), the normal camera 0%. On the way we found an error in our own test: some counted people were in no thermal picture, so the older numbers on these drives were too low. [Details](daylayer/joined/README.md).

Method, limits and all numbers: [daylayer/memory_live](daylayer/memory_live/README.md). Earlier test with simulated camera noise: [daylayer/memory_test](daylayer/memory_test/README.md).

### Seeing people and animals in the dark

| Question | Before | After | Details |
|---|---|---|---|
| Does training on night images help? Nearby pedestrians found, 2,000 night images | 58% | **67%** | [RESULTS](eval/RESULTS.md) |
| Does a thermal camera help? Nearby pedestrians at night, camera against trained thermal | 61% | **93%** | [THERMAL](eval/THERMAL.md) |
| How far? Pedestrians at 40 to 60 m, camera against trained thermal | 3% | **82%** | [DISTANCE](eval/DISTANCE.md) |
| Does it work on a thermal camera it never saw? Darkest scenes, trained on one against two cameras | 43% | **80%** | [MULTICAM](eval/MULTICAM.md) |
| Ten other night drives, people 30 to 60 m away, camera against our thermal detector | 24% | **68%** | [v9](daylayer/v9/README.md) |

![Pedestrians found at night by distance](docs/eval_distance_night.png)

- **Animals:** 74% of deer and 100% of foxes found at night, at camera spots the model had never seen ([ANIMALS](eval/ANIMALS.md)).
- **Real night drives in Berlin:** 72% of people got a steady warning. False warnings in the city are still a problem ([ZUT](eval/ZUT.md), [MULTICAM](eval/MULTICAM.md)).
- **High speed:** at 120 km/h a driver needs a warning about 257 m ahead. That takes a tele or high-resolution thermal camera ([RANGE](eval/RANGE.md)).
- **More:** [camera and thermal combined](eval/FUSION.md), [darkest roads](eval/DARKNESS.md)

![Animal outlines at night](docs/animal_outlines.jpg)

### Why look beyond the headlights?

We measured how far one can see along the road at **925 real night pedestrian crash sites** in two German states, using public laser height maps.

- At about **84%** of them (North Rhine-Westphalia 83.6%, Thuringia 85.0%), the road was open far enough to stop from the speed limit, but headlights reaching 60 m were not.
- This depends strongly on the headlights: with an 80 m reach it is 32.0% and 60.0%.

So at many of these places, light was the shorter limit, not the shape of the road. This does not prove that the system would prevent crashes. Method and code: [realroads](realroads/README.md).

## Limits

- Nothing here runs live in a car. All views are calculated afterwards from recordings.
- The day view has been built for two streets so far. Posts, trees and pavement at the sides can look bent or smeared.
- The day view is made from old photos. New road works or a fallen tree would not be in it, so tonight's camera must always win.
- The memory is a guess. It was hardly tested on cyclists or in the dark, and only one person in the exam came within 2 m of the car.
- The eye-tracking times are our own assumptions. Looking at someone does not always mean noticing them.
- No drivers have tested it. We cannot say yet that it makes driving safer.

## What already exists

Showing daytime recordings at night, gaze-based warnings and thermal night vision all exist in patents, research or products. We do not claim them as ours. In our searches so far we have not found a system that combines a day view, a memory of people the car has lost, and the driver's gaze. Sources: [LITERATURE.md](LITERATURE.md), sections 7 to 9.

## The first prototype (November 2026)

![First prototype on real night footage: without (left) and with (right)](docs/demo.gif)

*Original on the left, with hazards framed in calm amber on the right.*

It brightens the picture gently, finds people, cyclists and animals, tracks them and frames them. You can run it on your own video:

```bash
pip install -r requirements.txt
python night_confidence_demo.py my_night_drive.mp4 output.mp4 --side-by-side
```

<details>
<summary><b>Options</b></summary>

- `--side-by-side`: shows "without" and "with" next to each other
- `--labels`: shows class labels (Person, Cyclist, Animal) on the frames
- `--conf 0.25`: detection confidence threshold
- `--imgsz 960`: detection resolution; higher finds smaller pedestrians but is slower
- `--ground 0.5`: ignores "people" above road level, such as faces on billboards. Off by default, because it also removed real pedestrians in our test
- `--max-width 1280`: resizes large videos for speed
- `--model yolov8n.pt --imgsz 640`: faster but less accurate
- `--runway`: soft guide lights along the road edges, like an airport runway. Needs `pip install onnxruntime` and `yolop-640-640.onnx` from [YOLOP](https://github.com/hustvl/YOLOP) in `weights/`. Works on open roads with clear edges, patchy in dense traffic

The model weights (`yolov8s.pt`, about 22 MB) download on the first run. Without arguments, the program asks for the path to your video.

</details>

**Films:** [Concept film (2:12)](concept_film.mp4) · [Night city drive](demo_night_city.mp4) · [Rainy crossing](demo_rainy_crossing.mp4)

## Repository guide

| Folder | Content |
|---|---|
| [daylayer/](daylayer/README.md) | Day view, driver's-eye view, hazard memory, gaze cue (v2 to v10) and the memory test |
| [eval/](eval/RESULTS.md) | Detection tests with methods, tables and error ranges |
| [realroads/](realroads/README.md) | How far one can see at real crash sites |
| [carla_sim/](carla_sim/README.md) | Driving simulation |
| [paper/](paper/draft.md) | Paper draft, in progress |
| [docs/figures/](docs/figures/make_figures.py) | Code that draws the figures on this page |

## Data and credits

- **Joined film and the ten-drive tests:** DSERT-RoLL (Jeong et al.), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pictures are modified.
- **Rain and radar film:** CMHT Autonomous Dataset, McMaster University (Zhang et al. 2025), CC0. Pictures are modified; number plates are blurred.
- **San Francisco film and memory test:** PandaSet by Scale AI and Hesai, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) plus its dataset terms. Pictures are modified; heads and number plates are blurred. The licensors do not endorse this project.
- **Detection tests:** BDD100K, Teledyne FLIR ADAS, KAIST and ZUT; sources are in the [eval](eval/RESULTS.md) documents.
- **Day view:** first developed on a small non-commercial set based on Oxford RobotCar. Oxford withdrew the full dataset in October 2026, so no pictures from it are shown here.
- **Demo footage:** "Taxis driving through the streets at night" and "Times Square during a rainy night" from [Mixkit](https://mixkit.co), Mixkit License.

# Night Confidence

**A driver-assistance research prototype for driving at night. It gives the driver a clear view of the dark road, finds people the eye and the camera miss, and remembers them when they are out of sight.**

Author: Saga Dileep Sai, M.Sc. Robotic Systems Engineering, RWTH Aachen · Independent project, not affiliated with any car maker

`Status: research prototype, runs offline, not for use on the road` · [Project diary](DIARY.md) · [Literature review](LITERATURE.md)

[![Everything on one screen: the driver's view in the middle, every sensor around it](docs/cockpit.gif)](Night_Confidence_Cockpit.mp4)

*The whole system on one screen, on real night recordings. In the middle what the driver sees, around it each sensor with its readings: normal camera, thermal camera, radar, memory, danger colour, driver's eyes (simulated) and wipers (simulated).*

**[Watch the whole system (77 s)](Night_Confidence_Cockpit.mp4)** · **[The same at up to 70 km/h (76 s)](Night_Confidence_Cockpit_Fast.mp4)** · [What is real and what is simulated](daylayer/cockpit/README.md)

[![At speed in heavy snow: both cameras almost blind, the radar still has every vehicle](docs/cockpit_fast.gif)](Night_Confidence_Cockpit_Fast.mp4)

*60 km/h in heavy snow. Both cameras are almost blind, the radar still gives every vehicle with distance and speed. White line: here we would stand if we braked now.*

[![Rain at night: the joined system finds a person the normal camera hardly shows, and remembers them beside the car](docs/joined.gif)](Night_Confidence_Joined.mp4)

*Everything joined, on a real recording from Korea. Thermal camera, normal camera, radar and memory work as one system. The person crossing in the rain is hardly visible in the normal camera.*

**[Watch the joined film (48 s)](Night_Confidence_Joined.mp4)** · [How it was measured](daylayer/joined/README.md)

[![Night snow: two people beside the lane, found by heat](docs/snow.gif)](Night_Confidence_Snow.mp4)

*Snow at night, weather the system was never trained on. Two people stand beside the lane, almost lost behind drops on the glass.*

**[Watch the snow film (45 s)](Night_Confidence_Snow.mp4)** · [The exam behind it](daylayer/joined/NIGHT_EXAM.md)

[![Rain at night: the thermal camera finds a cyclist, the radar finds the car behind the headlights](docs/rain_and_radar.gif)](Night_Confidence_Rain_and_Radar.mp4)

*Night rain in Hamilton, Canada. The headlights of an oncoming car blind the normal camera. The thermal camera finds the cyclist from about 50 m, the radar hears the hidden car from 105 m and measures its speed.*

**[Watch the rain film (58 s)](Night_Confidence_Rain_and_Radar.mp4)** · [How it was made and measured](daylayer/v11/README.md)

[![San Francisco at night, then the clear night view](docs/san_francisco.gif)](Night_Confidence_San_Francisco.mp4)

*The clear night view on a street in San Francisco. First tonight's cameras, then what the driver would see, with tonight's people and cars in it. Dashed figures are people the front camera has already lost.*

**[Watch the full film (39 s)](Night_Confidence_San_Francisco.mp4)** · [How it was made and checked](daylayer/v8/README.md)

## Stages

**[Watch stage 7 (36 s)](Night_Confidence_Stage_7.mp4)**

| Stage | What came | |
|---|---|---|
| 1 | The idea, the design of the view, a concept film | done |
| 2 | A working prototype on real night videos | done |
| 3 | Measured on 2,000 night pictures and taught for the night | done |
| 4 | The heat camera | done |
| 5 | The clear night view from the driver's seat, and the memory | done |
| 6 | Heat, camera, radar and memory joined, tested on 32 unseen drives | done |
| **7** | **Live on a laptop, with a light that guides the eyes and goes quiet** | **now** |
| 8 | [Animals](daylayer/animals/README.md): 95 % of real deer filmed from a car (30 % before); too late on fast roads; separate test version | in work |
| later | Dark country roads | |

## The problem

At night a driver sees about as far as the headlights reach. A normal camera struggles too: on ten night drives it found 42% of the people, and none in the rain. And a front camera forgets a person as soon as they leave its picture, even when they are still right beside the car.

## The approach

![What the driver sees: missed, seen, lost by the camera, no conflict possible](docs/figures/driver_view.svg)

*Drawing of the idea.*

| Module | What it does | Status |
|---|---|---|
| **Clear night view** | Makes the dark road visible from the driver's seat, with earlier pictures of the same road or by brightening tonight's picture. Tonight's real people and vehicles stay on top. | Works offline on recorded streets |
| **Hazard perception** | Thermal camera, normal camera and radar together find people, cyclists and vehicles in the dark, in rain and in snow. | Passed an exam on 32 unseen night drives |
| **Temporary hazard memory** | Keeps a person as a "ghost" after the camera loses them, and deletes them once they can no longer reach the car. | Works offline; beside the car it had the right place in 20 of 35 night moments |
| **Time-to-conflict colours** | Yellow, then red, like a parking sensor. Each driver chooses when yellow and red start; red has a fixed safety minimum. | Works offline |
| **Gaze-aware alerts** | If the driver has not looked at a hazard, a cue guides the eyes there. Once it is seen, the alert goes quiet, but only if the danger has not grown. | Logic works, eyes are simulated |
| **Night-comfort rendering** | Dims and warms the picture, so it does not dazzle eyes that are used to the dark. | Works, not measured on a real display |

![System architecture](docs/figures/architecture.svg)

## Progress

![Progress](docs/figures/progress.svg)

**In work now**

- [The system live on a laptop](daylayer/live/README.md): it keeps up with a night drive, next is making it faster
- Everything new combined in one system: tested, [did not beat the old one](daylayer/system2/README.md), so the old one stays
- Thermal cameras of other makes: teaching the detector [another car's camera](daylayer/next_car/RESULT.md) halved its false alarms but failed our test
- Wet snow and dirt on the cameras, where the system still fails: a [camera shield with a small wiper](docs/CAMERA_SHIELD.md) (design idea)
- Memory: fewer wrong places, better for people who walk

**Next**

- Real-time speed
- A real eye tracker
- A study with drivers at night

Every step, including the ones that failed, is in the [project diary](DIARY.md).

## Results at night

### The night exam: 32 drives the system had never seen

| | People found in snow | False alarms per 100 pictures |
|---|---|---|
| Normal camera alone | 40% | 2 |
| Both thermal detectors | 48% | 3 |
| **Everything joined** | **66%** | **3** |

Rules published before, alarm limits fixed before, one try. With equally many false alarms for all it is 70% against 55%. Only 11 different people, all snow drives from one night. [All numbers and limits](daylayer/joined/NIGHT_EXAM.md)

### Another car, another country: 4,437 night moments with fog and snow

| People found, 1 false alarm in 10 pictures | Clear | Light fog | Dense fog | Snow | All |
|---|---|---|---|---|---|
| Normal camera alone | 67% | 70% | 82% | 81% | 75% |
| Everything joined, first try | 64% | 63% | 70% | 75% | 70% |
| **Everything joined, repaired** | **78%** | **76%** | **85%** | **86%** | **81%** |

The first try failed: people close together were melted into one. The repaired version passed, but the test had been counted once before, so this is weaker proof. On this car nearly all of the gain comes from judging the camera's finds better, not from the thermal camera. [All numbers and limits](daylayer/next_car/RESULT.md)

### Rain and dry nights: ten drives

| People found, 1 false alarm in 10 pictures | Rain | Dry | All |
|---|---|---|---|
| Normal camera alone | 0% | 48% | 42% |
| Both thermal detectors | 73% | 82% | 81% |
| **Everything joined** | **80%** | **87%** | **86%** |

These drives were used while building the system, and rain is only 45 labelled moments. [Details](daylayer/joined/README.md)

### Memory: people beside the car that no camera sees

- On the ten night drives the memory had the right place in **20 of 35 moments**, 14 of them outside both cameras. It also kept 61 places in 449 pictures where no person is labelled.
- An earlier version on other drives remembered only 6 of 24 people in the dark, because the camera had not seen them in the first place. This is why the thermal camera and the radar were added. [Details](daylayer/memory_live/README.md)

### Wipers for the cameras: one eye is always open

Small wipers keep the camera windows clear and take turns. While one camera is wiped, the open sensors and the memory take over. With a virtual wiper on 16 real night drives the system still knows **77%** of the people while a wiper moves, 79% without a wiper, with the same number of false boxes. If both are wiped at once it is 74%. The first count failed because of false boxes and was repaired. No real wiper has been built. **[Film (43 s)](Night_Confidence_Wiper.mp4)** · [Details](daylayer/wiper/README.md)

### Seeing people and animals in the dark

| Question | Before | After | Details |
|---|---|---|---|
| Does training on night images help? Nearby pedestrians found, 2,000 night images | 58% | **67%** | [RESULTS](eval/RESULTS.md) |
| Does a thermal camera help? Nearby pedestrians at night, camera against trained thermal | 61% | **93%** | [THERMAL](eval/THERMAL.md) |
| How far? Pedestrians at 40 to 60 m, camera against trained thermal | 3% | **82%** | [DISTANCE](eval/DISTANCE.md) |
| Does it work on a thermal camera it never saw? Darkest scenes, trained on one against two cameras | 43% | **80%** | [MULTICAM](eval/MULTICAM.md) |
| Ten night drives, people 30 to 60 m away, normal camera against everything joined | 26% | **82%** | [JOINED](daylayer/joined/README.md) |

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
- The clear view with earlier pictures has been built for a few streets. These pictures are taken in daylight. New road works or a fallen tree would not be in them, so tonight's camera must always win. Things at the sides can look bent or smeared.
- The memory is a guess. It was tested on few people in the dark and hardly on cyclists.
- The eye-tracking times are our own assumptions. Looking at someone does not always mean noticing them.
- No drivers have tested it. We cannot say yet that it makes driving safer.

## What already exists

Showing daytime recordings at night, gaze-based warnings and thermal night vision all exist in patents, research or products. We do not claim them as ours. In our searches so far we have not found a system that combines a clear view made from daytime pictures, a memory of people the car has lost, and the driver's gaze. Sources: [LITERATURE.md](LITERATURE.md), sections 7 to 9.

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
| [daylayer/](daylayer/README.md) | Clear night view, joined sensors, night exam, hazard memory, gaze cue |
| [eval/](eval/RESULTS.md) | Detection tests with methods, tables and error ranges |
| [realroads/](realroads/README.md) | How far one can see at real crash sites |
| [carla_sim/](carla_sim/README.md) | Driving simulation |
| [paper/](paper/draft.md) | Paper draft, in progress |
| [docs/figures/](docs/figures/make_figures.py) | Code that draws the figures on this page |

## Data and credits

- **Joined film, snow film, ten-drive tests and night exam:** DSERT-RoLL (Cho et al., CVPR 2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), not for commercial use (earlier versions of this page and the credits in the films wrongly said CC BY 4.0). Pictures are modified.
- **Rain and radar film:** CMHT Autonomous Dataset, McMaster University (Zhang et al. 2025), CC0. Pictures are modified; number plates are blurred.
- **San Francisco film and memory test:** PandaSet by Scale AI and Hesai, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) plus its dataset terms. Pictures are modified; heads and number plates are blurred. The licensors do not endorse this project.
- **Who can get in our way:** PIE (Rasouli et al., ICCV 2019), MIT licence, annotations only.
- **Second eye test:** KAIST Multispectral Pedestrian (Hwang et al., CVPR 2015), CC BY-NC-SA 4.0. Its pictures are not in this repository.
- **Detection tests:** BDD100K, Teledyne FLIR ADAS, KAIST and ZUT; sources are in the [eval](eval/RESULTS.md) documents.
- **Clear view:** first developed on a small non-commercial set based on Oxford RobotCar. Oxford withdrew the full dataset in October 2026, so no pictures from it are shown here.
- **Demo footage:** "Taxis driving through the streets at night" and "Times Square during a rainy night" from [Mixkit](https://mixkit.co), Mixkit License.

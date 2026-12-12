# Night Confidence: prototype demo

**Giving drivers eyes at night.** A concept for safer, calmer night driving, with a working computer-vision prototype.

Author: Saga Dileep Sai, M.Sc. Robotic Systems Engineering, RWTH Aachen

**The goal: full darkness, where human eyes alone are not enough.** Extra training data is welcome, but every result is judged by how well it works in the dark, and nothing may make it worse there.

📓 **[Project diary](DIARY.md):** how the project grew, from the first idea to the latest test, including what went wrong.

![Night Confidence prototype on real night footage: without (left) and with (right)](docs/demo.gif)

*The prototype on a real night drive: original on the left, Night Confidence on the right. Pedestrians are framed in calm amber.*

## The idea

Night driving is stressful and dangerous. Many drivers strain their eyes, get blinded by glare, or avoid driving after dark altogether; older drivers most of all. Night Confidence combines sensors a modern car already has (thermal camera, radar, front cameras, head-up display) with AI computer vision and a fleet-refreshed daytime road layer. The driver sees the real night, gently lifted, with every hazard framed early in calm amber.

## Concept film

[![Concept film: before and after](docs/preview_film.jpg)](concept_film.mp4)

[**Watch the concept film (2:12)**](concept_film.mp4): three friends and the problems of night driving, the equipment, a before-and-after comparison, more ideas for the future, and this working prototype.

## What this prototype does

For each frame of a night driving video:

1. **Lift:** gently brightens the real image (CLAHE on the lightness channel). Nothing is invented.
2. **Detect:** a YOLOv8 model finds people, cyclists, motorbikes and animals. It runs on the original frame; the lift is only for what the driver sees ([why](eval/RESULTS.md)).
3. **Track:** keeps a stable ID on each hazard, so frames don't flicker. An optional ground check (`--ground 0.5`) ignores "people" whose feet are above road level, such as faces on billboards.
4. **Frame:** draws a calm amber frame around each hazard. Text labels are off by default and can be switched on.
5. **HUD:** a small "Night Confidence" indicator with a hazard count, plus an amber edge glow when a hazard is close.

## Run it

```bash
pip install -r requirements.txt
python night_confidence_demo.py my_night_drive.mp4 output.mp4 --side-by-side
```

Options:

- `--side-by-side`: shows "without" and "with" next to each other
- `--labels`: shows class labels (Person, Cyclist, Animal) on the frames
- `--conf 0.25`: detection confidence threshold (default 0.25)
- `--imgsz 960`: detection resolution in pixels (default 960; higher finds smaller pedestrians but is slower)
- `--ground 0.5`: ground check; ignores hazards whose bottom edge is above this fraction of the image height (off by default; use 0.5 for billboard-heavy streets)
- `--max-width 1280`: resizes large videos for speed
- `--model yolov8n.pt --imgsz 640`: a faster but less accurate setup (default is `yolov8s.pt` at 960 px)

The model weights (`yolov8s.pt`, about 22 MB) download automatically on the first run.

You can also run it from IDLE: open the file and press F5. With no arguments, it asks for the path to your video and saves the result next to it.

## Runway lights (new)

`--runway` draws soft guide lights along the road edges, like an airport runway at night: cool blue-white along the edges, a faint warm centre row, and a slow wave of brightness running forward. Amber stays reserved for hazards. A road-area model ([YOLOP](https://github.com/hustvl/YOLOP), MIT licence) finds the road; lights only appear where an edge is actually seen, and fade out when the road is unclear. Setup: `pip install onnxruntime` and put `yolop-640-640.onnx` from YOLOP's `weights/` folder into `weights/`.

Honest status: it works well on open roads with clear edges; in dense city traffic, where parked cars form the "edge", it is patchy. Built in [runway.py](runway.py).

## Measured: 2,000 real night images

The videos show the idea; this test measures it. I ran the prototype's detector on 2,000 night and 500 daytime dashcam images from BDD100K (UC Berkeley), with ground-truth labels.

![Day vs night](docs/eval_day_vs_night.png)

- **Night is the real problem.** The same detector finds 77% of nearby pedestrians by day but only 58% at night. For cyclists and motorbikes it drops from 60% to 28%.
- **Brightening helps the driver, not the AI.** Running detection on the brightened image did not help, and for vehicles it found 10 points fewer. So the prototype now detects on the original frame and brightens only the driver's view.
- **One of my own filters was wrong.** The billboard filter removed 12 points of nearby pedestrians on real dashcam images, so it is now off by default.
- **Training on night images closes much of the gap.** I trained the detector on about 1,740 other night images in Colab. On the same 2,000 test images, it now finds **67%** of nearby pedestrians (was 58%) and **90%** of nearby vehicles (was 75%). The price: a few more false alarms.

![Before and after night training](docs/eval_night_before_after.png)

- **Adding day and dusk images to the training** keeps the night results (66% of nearby pedestrians, 91% of vehicles) and makes the model steadier at dusk, when the system switches on. Details: [eval/RESULTS.md](eval/RESULTS.md), section 5.

- **A thermal camera sees what the normal camera misses.** On 311 real night scenes filmed by both cameras at once (FLIR ADAS), the same detector found **84%** of nearby pedestrians in the thermal image but only **61%** in the normal image, with fewer false alarms. And this was without ever training it on thermal images. It still found 87% of people who looked *colder* than a sun-heated road, because it recognises shape, not just heat. Details: [eval/THERMAL.md](eval/THERMAL.md).

- **Trained on thermal images, it gets better still.** After training on FLIR's 4,129 thermal training images, it finds **93%** of nearby pedestrians at night, against 61% with the normal camera. At the same false-alarm level as before it still finds 89%.

![Normal vs thermal vs thermal-trained](docs/eval_thermal_trained.png)

- **It sees further.** At 40–60 m the normal camera found only 3% of pedestrians at night; the thermal-trained model found 82%. That covers the emergency stopping distance up to about 80 km/h and gives about 2 more seconds of warning at 70–80 km/h. The 100 km/h country-road case (80 m+) is not measured yet. Details: [eval/DISTANCE.md](eval/DISTANCE.md).

![Pedestrians found at night by distance](docs/eval_distance_night.png)

- **Animals at night.** Trained on camera-trap photos (44% infrared at night) and tested on camera spots it had never seen, the animal model finds **74% of deer and 100% of foxes at night**, and names them correctly almost every time it finds them. It also outlines the animal's shape. Wild boar could not be tested yet (too few camera spots). Details: [eval/ANIMALS.md](eval/ANIMALS.md).

![Animal outlines at night](docs/animal_outlines.jpg)

- **The darkest scenes.** The darker the road, the worse the normal camera sees people: 62% → 53% → 49% of nearby pedestrians from the brightest to the darkest third of night images. Night training holds up in the dark, and thermal measures heat, not light, so it should not drop there. A direct thermal test on truly dark roads is still open. Details: [eval/DARKNESS.md](eval/DARKNESS.md).
- **Darker roads, new cameras (KAIST, Korea).** On 796 night frames from a different car and thermal camera, in the darkest third the normal camera finds only 20% of nearby people at a calm false-alarm level, thermal **60%**. A model trained on one thermal camera (FLIR) did worse on the new one, but combining it with the untrained model fixed most of that. Details: [eval/DARKNESS.md](eval/DARKNESS.md).

![KAIST night: nearby people found](docs/eval_kaist_dark.png)

- **Warning distance at 100–120 km/h.** For an older driver to stop calmly, the warning must come about **190 m** ahead at 100 km/h and **257 m** at 120 km/h (2.5 s reaction, firm braking). Shrinking real night thermal frames shows a person must be about **20 px tall** to be found 3 times in 4 in one frame (1280 px input). A wide 640×512 thermal camera reaches only about 65–95 m, so 120 km/h needs a tele thermal view or a 1280×1024 sensor. In a simulated approach at 120 km/h with a 12° tele thermal view, a steady warning (person seen in 3 of 5 frames) comes at a median of **231 m**: 77% of people by 190 m, 90% by 150 m. Details: [eval/RANGE.md](eval/RANGE.md).

![People found by height in pixels](docs/eval_range_pixels.png)

![Steady warning by distance, simulated approach at 120 km/h](docs/eval_approach_120kmh.png)

- **Real German night drives (ZUT, Berlin).** 110 minutes, 19,727 thermal frames, 8,211 people, a new 320×240 camera the model never saw. With the steady rule (seen in 2 of 3 frames), 68% of people get a warning, and 9 in 10 of those within 1 second of first being visible. Two real problems: the new camera drops single-frame finding to 59% (FLIR: 93%), and in the city there are 8.6 false steady warnings per 10 minutes at the calm threshold (1.4 at a stricter one). Next: train on several thermal cameras. Details: [eval/ZUT.md](eval/ZUT.md).

- **Trained on two thermal cameras.** Training on FLIR (USA) + ZUT (Germany) made the model far better on a third camera it never saw (KAIST, Korea): nearby people found in the darkest scenes **43% → 80%**, all night frames 54% → 74%, at a calm false-alarm level. On the German night drives: 72% of people warned (was 68%) with fewer false warnings; the original camera stayed at 93%. Details: [eval/MULTICAM.md](eval/MULTICAM.md).

![Unseen camera: nearby people found](docs/eval_kaist_multicam.png)

- **Combining both cameras.** At night, thermal does almost all the work: with a calm alert threshold (≤ 0.2 false alarms per frame) it finds 82% of nearby people, and adding the normal camera changes little. The camera stays as a backup for the cases thermal misses. Details: [eval/FUSION.md](eval/FUSION.md).

Full method, tables, confidence ranges and limits: [eval/RESULTS.md](eval/RESULTS.md).

## Results on real night footage

[![Night city demo](docs/preview_city.jpg)](demo_night_city.mp4)

[**`demo_night_city.mp4`**](demo_night_city.mp4) shows a real night drive through a city, without (left) and with Night Confidence (right). Pedestrians on the sidewalks are framed in amber; the view is gently lifted.

Footage: "Taxis driving through the streets at night" from [Mixkit](https://mixkit.co), used under the Mixkit License.

[![Rainy night stress test](docs/preview_rain.jpg)](demo_rainy_crossing.mp4)

[**`demo_rainy_crossing.mp4`**](demo_rainy_crossing.mp4) is a stress test: a rainy night crossing in Times Square, filmed from street level. Rain, wet reflections, umbrellas and billboards full of faces. The prototype framed up to 13 pedestrians at once, ignored the faces on the billboards, and turned on the amber edge glow when people came close to the camera.

Footage: "Times Square during a rainy night" from [Mixkit](https://mixkit.co), used under the Mixkit License.

What I learned while testing:

- The smallest model (YOLOv8n at 640 px) missed several distant pedestrians. YOLOv8s at 960 px found most of them, at about 3× the compute.
- The detector framed people printed on a billboard. A simple ground check (feet must be below road level) removed these false alarms in this clip (run with `--ground 0.5`). Measured on 2,000 dashcam images it cost too many real pedestrians, so it is off by default now.

## Honest limits

- It uses a normal camera video, not a thermal camera, so very dark objects can still be missed.
- The model is a general-purpose one trained mostly on daytime images. Deer are not a separate class, so animals may get a general label.
- The fleet day layer, runway-style road lights and head-up display from the concept are not part of this prototype yet.

## Next steps

- Confirm objects over several frames to cut flickering false alarms
- Add deer and wild boar to the detector
- Measure how much earlier hazards are framed compared with headlights alone

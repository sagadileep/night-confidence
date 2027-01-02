# Night Confidence: project diary

An honest log of how this project grew: what I did, what went wrong, what I learned
and what I decided. Newest entries at the bottom.

*Independent student concept by Saga Dileep Sai (M.Sc. Robotic Systems Engineering,
RWTH Aachen). Not affiliated with BMW or any carmaker.*

**How I work:** I build this with an AI assistant (Claude). It helps me write code,
render the film and draft documents. The idea, the decisions and the direction are
mine, and every result here was run and checked.

---

## Late November 2026: the first idea

**Idea:** a "VR edition" for cars. Many people are afraid of driving at night. What if
glasses or the car's screen could show the road as if it were daytime? Sensors and
computer vision would find the real obstacles and place them into real daytime photos
of the same road (Street View-style pictures, not AI-made scenes).

**First honest check:**
- Night vision already exists in some premium cars (thermal cameras with a picture on
  the dashboard). So "a car that sees at night" alone is not new.
- VR glasses for the driver are not realistic: they block the real view and would not
  be legal or safe.
- Old daytime photos go stale: parked cars, roadworks and new signs. Showing them as
  if they were live could mislead the driver.

**Decisions:**
- Show the **real night view, gently brightened**, with hazards made clearer. The
  daytime road layer is only background context, refreshed by the car fleet.
- Show it on the **head-up display**, with the infotainment screen as the simpler option.
- Main users: **older, safety-minded drivers** who avoid driving at night.
- It is **not free**: it is a paid software upgrade for the car.
- Rollout: start with selected cities and their outskirts, first in **dark zones and
  zones with many night accidents**, then grow with usage data.
- I first thought of paying people to photograph roads. I dropped it, because cars that
  already drive these roads can refresh the layer better.

## Late November 2026: designing the view

- Hazards (people, cyclists, animals, cars) get a **calm amber frame**.
- Text labels like "Person" are **off by default** and can be switched on, so the view
  stays clean.
- The road edges get **airport-runway-style lights**.
- My guiding line: *this is just the seed of an idea, which can grow into a tree of ideas.*

## Late November 2026: pitch deck and concept film

- **Pitch deck (24 slides):** problem, users, the idea, how it works, equipment,
  before/after, business model, rollout, risks, what's new, and further ideas for
  using the right technology in the right place.
- **Concept film (2:12):** three friends at night. One decides not to drive, one drives
  scared, and one has a sudden accident. Then the same night with Night Confidence.
  Rendered in Python (procedural graphics with skia-python and ffmpeg) with a
  synthesized soundtrack, not stock footage.
- **Lesson:** the solution has to be shown more convincingly than the problem. I
  reworked the film so the "after" part is the strongest.

## 25 November 2026: working prototype

I don't own a car, so I tested on free night-driving clips from Mixkit.

**Built:** a Python prototype that takes a night video, brightens it gently (CLAHE on
the lightness channel), finds hazards with YOLOv8, tracks them, and draws amber
frames and a small HUD.

**What went wrong, and how I fixed it:**
- The glow effect blurred the whole frame. It is now drawn on a separate layer.
- Tracking failed because a library (`lap`) was missing.
- The smallest model (YOLOv8n at 640 px) missed distant pedestrians, so I switched to
  YOLOv8s at 960 px.
- In Times Square it framed faces on billboards, so I added a "ground check".
- **Stress test:** in rainy Times Square it framed up to 13 pedestrians at once.

**Published:** public GitHub repo with code, demos and the film
(commits `b8858a5` to `c3e1c13`).

## 28 November 2026: cleaning up the repo

- Fixed the README (correct model and options) and added preview images and a GIF
  (`d5de7c5`).

## 3–4 December 2026: going public

- Added the project to my LinkedIn profile, with a before/after picture.
- **4 Dec:** LinkedIn post with the concept film and the GitHub link.

## 9 December 2026: measuring it on 2,000 real night images

**Question:** the videos look good, but how well does it really see at night?

**Test:** 2,000 night and 500 daytime dashcam images from BDD100K (UC Berkeley), with
labels for every pedestrian, cyclist and vehicle. I ran the prototype's detector and
compared its output with the labels. I counted "nearby" road users (at least 60 px
tall) separately, because they matter most for the driver.

**Results** (`096ac93`, details in [eval/RESULTS.md](eval/RESULTS.md)):

| Nearby road users found | Day | Night |
|---|---|---|
| People | 77% | **58%** |
| Cyclists & motorbikes | 60% | **28%** |
| Vehicles | 93% | **75%** |

**What I learned:**
1. **Night really is the problem.** It is now measured, not assumed.
2. **Brightening helps the driver's eyes, not the AI.** Detection on the brightened
   image was no better, and found about 10 points fewer vehicles.
   → The prototype now detects on the original frame and brightens only the view.
3. **My own billboard filter was wrong for real dashcam images.** It removed 12 points
   of nearby pedestrians. → Now off by default (`--ground 0.5` still turns it on).

Two of my three findings went against my own first design. That is the point of
measuring.

**Next:** brightening alone won't close the gap, so the detector itself must get
better at night. I built a Colab notebook (`86cc07c`) that trains the detector on
about 1,900 *other* night images and re-runs exactly the same test.

## 9 December 2026 (evening): training the detector for night

**Goal:** make the AI itself see better at night, since brightening could not.

**Done:** ran my Colab notebook on a free T4 GPU. It trained YOLOv8s on about 1,740
BDD100K night images that are **not** in the test set (22 epochs, about 25 minutes),
then re-ran exactly the same test on the same 2,000 night images.

**Results** (details in [eval/RESULTS.md](eval/RESULTS.md), section 4):

| Nearby found at night | Before | After |
|---|---|---|
| People | 58% | **67%** |
| Cyclists & motorbikes | 28% | 35% (likely, not certain) |
| Vehicles | 75% | **90%** |

**What I learned:**
- Training on night data works far better than brightening: about half of the
  day–night gap for pedestrians is gone, and most of it (about 80%) for vehicles.
- It has a price: a few more false alarms (0.14 instead of 0.09 per image for people),
  and weaker by day for cyclists and motorbikes (60% → 47%). Animals are not in this
  dataset, so I couldn't test them.
- The original model gave identical numbers in Colab and in my first test, so the
  comparison is fair.

**Decision:** a car would use the night model only at night. Better still: one model
trained on day and night images together.

**Next:** train on day + night together and check that day performance holds.

## 10 December 2026: thermal camera vs normal camera

**Thinking first:** Night Confidence only runs at night, so day performance matters less
than I thought. The real question is the thermal camera. I asked: what about hot summer
nights, when the road is as warm as a person? My answer: the AI should recognise the
**shape and movement** of a living being, not just a heat difference.

**Test:** 311 real night scenes from the FLIR ADAS dataset, each filmed by a thermal and
a normal camera at the same moment. The same detector (never trained on thermal) ran
on both.

**Results** (details in [eval/THERMAL.md](eval/THERMAL.md)):

| At night | Normal camera | Thermal camera |
|---|---|---|
| Nearby people found | 61% | **84%** |
| Nearby vehicles found | 76% | **85%** |
| False alarms per frame (people) | 0.62 | **0.44** |

**What I learned:**
- Thermal finds about 24 more nearby pedestrians out of every 100 at night. Night
  hardly affects it: by day it scores almost the same.
- My shape idea holds. On sunny days the hot road made more than half of the people
  look *colder* than their surroundings, and the detector still found 87% of them.
- Weak spot: the few night cases with low heat contrast were found less often, but
  there were too few to measure properly. Hot summer nights need their own test.

**Also running:** a Colab training on day + night images together. It's a plus,
not a must, since the feature only runs at night.

**Next:** train the detector on thermal images, then combine thermal + normal camera.

## 10 December 2026 (afternoon): one model for day and night

**Done:** the Colab run trained one model on about 1,930 night, 1,930 day and 780
dusk images (about 57 minutes on a T4) and re-ran the same tests.

| Nearby found | Original | Night only | Day + night |
|---|---|---|---|
| People, night | 58% | 67% | **66%** |
| Vehicles, night | 75% | 90% | **91%** |
| People, day | 77% | 76% | **81%** |
| Cyclists & motorbikes, day | 60% | 47% | **58%** |

**What I learned:** mixing day and night keeps the night gains and removes the day
losses. People false alarms are back to the original level. The cost is more vehicle
false alarms, which matter less because the HUD frames people, cyclists and animals.

**Decision:** the day + night model is the camera detector from now on.

**Next:** train the detector on thermal images.

## 10 December 2026 (evening): training on thermal images

**Done:** trained the detector on FLIR's 4,129 thermal training images in Colab (about
40 minutes), then re-ran the thermal test on the 311 night scenes it had never seen.

| Nearby found at night | Normal camera | Thermal, original | Thermal, trained |
|---|---|---|---|
| People | 61% | 84% | **93%** |
| Cyclists & motorbikes | 34% | 34% | **79%** (few examples) |
| Vehicles | 76% | 85% | **96%** |

**What I learned:**
- Thermal + training is the strongest setup so far: about 33 more nearby pedestrians
  out of every 100 than the normal camera.
- It also gives more false alarms at the same threshold. With a stricter threshold
  (0.45) the false alarms match the original model, and it still finds 89%.
- The low-contrast cases improved slightly, but there are still too few to be sure.

**Decision:** the thermal-trained model is the core night detector. The alert threshold
has to be tuned, because a calm HUD needs few false alarms.

**Next:** combine thermal + normal camera, and decide on the alert threshold.

## 10 December 2026 (evening): how far ahead can it see?

**Why:** Night Confidence is mainly for dark roads outside cities. There, the speed is
higher, so the real question is *how far ahead* the system finds someone, compared with
the stopping distance.

**Done:** estimated each pedestrian's distance from their size in the thermal image
(camera field of view 37°, person 1.7 m), then measured how many each setup found per
distance band, on the same 311 night scenes.

| Distance | Normal camera | Thermal, trained |
|---|---|---|
| 0–20 m | 84% | 94% |
| 20–40 m | **24%** | **91%** |
| 40–60 m | **3%** | **82%** |

**What I learned:**
- The normal camera is reliable only to about 20 m, which is enough to stop from about
  40 km/h. Thermal stays reliable to about 60 m, enough to stop from about 80 km/h:
  about 2 more seconds of warning.
- For 100 km/h country roads the car needs 80 m or more, and this dataset has almost
  no labelled people that far away. That is the next gap.

**Next:** runway lights and the show clip for Dad; later, long-range data (80–150 m) and animals.

## 10 December 2026 (evening): runway lights in the prototype

**Goal:** bring the runway lights from the concept film into the real prototype.

**Done:** `--runway` option ([runway.py](runway.py)). A road-area model (YOLOP, trained on
BDD100K including night) finds the road straight ahead. The left and right edges are
fitted as smooth curves, smoothed over time, and lights are drawn along them: closer
together further away, cool blue-white on the edges, a faint warm centre row, and a slow
wave of light running forward. Amber stays for hazards only.

**What went wrong / what I learned:**
- First try: almost no lights visible. The road patch was searched at the very bottom of
  the image, where the car's own bonnet is.
- Curves bent wildly where an edge was only seen for a short stretch. Now each side is
  only drawn where it was actually seen, with straight lines for short stretches.
- It looks right on open roads and highways. In city traffic the "edge" is often a row
  of parked cars, so the lights are patchy. Country roads, the real use case, should suit it best.

**Decision:** keep lights honest: no light where no edge is seen.

**Next:** a show clip for Dad. This needs a real dark-road driving video. The FLIR night
frames are bright city streets at about 10 frames per second, which isn't good enough.

## 10 December 2026 (evening): my design rule, and a show clip for Dad

**My idea: use every source the car has.** Like a map that already knows the road
shape: the system should combine everything it has and trust each source as much as
it deserves. Map (OpenStreetMap) for the road shape far ahead and the next curve, the
normal camera for exact edges close by, thermal for people and animals in the dark,
radar for distance and movement in fog or rain. When a source is missing or the sources
disagree, the view shows *less*, never more. (Google Maps data can't be used this way
under its terms; OpenStreetMap can. GPS alone is a few metres off, so the map gives the
far shape and the camera corrects it close by.)

**Show clip:** I needed a real dark country road. The thermal dataset's night frames
are bright city streets at about 10 frames per second, so I used a free Pexels clip of a
European country road at night: no streetlights, reflector posts, oncoming cars. It is
shown side by side, plain view vs Night Confidence (brightened view, runway lights,
day + night camera model), with a title and an end card.

**Honest limits:** no person or animal appears in the clip, so no amber frames show
("Road clear"). It is a normal camera, not thermal. Runway lights follow the right edge
well; the left edge only shows where it is seen.

**Next:** show it to Dad and write down his exact words. Map + camera test with OpenStreetMap.

## 10 December 2026 (night): runway lights that reach far ahead

**My feedback on the first clip:** the lights stopped too close to the car. At higher
speed the driver needs to see further, and the lights should flow past the car like
real runway lights.

**Done:** a concept renderer ([concept_runway_demo.py](concept_runway_demo.py)) for this road:
- Lights follow **my own lane**: the centre line on the left, the road edge line on the right.
- They are **fixed to the road** (every 6 m), so they come towards the car and pass it.
- **Bright close by, softer far ahead**, all the way towards the horizon.
- **Reach grows with speed:** stopping distance plus 2 seconds of travel, for example
  about 100 m at 80 km/h.
- **Speed** is estimated from how often the centre-line dashes pass (about 80 km/h on
  average). In a car it would come from the speedometer; road shape far ahead from map + GPS.

**Honest limits:** speed and the road ahead are reconstructed from the video, not
measured. At one sharp bend the far lights cross. The video is blurry; no hazards appear.

**Next:** show v2 to Dad.

## 10 December 2026 (night): runway lights paused

**What I saw:** on curves, the far lights in the concept clip run straight ahead, off the
road and into the wall, while the road bends. Honestly that's a 10/100 for curves.

**Why:** beyond the headlights the camera sees nothing, so the code assumed the road
continues straight. A real car can do this properly because it has map + GPS (where the
road bends), motion sensors (exact speed and turning), a calibrated camera and lane
tracking over time. A blurry stock video has none of these.

**Decision:** runway lights are paused. The idea stays in the concept; the near-range
version (lights only where the edge is seen) stays in the prototype. Later, with map
data and a dataset that has GPS, they get a proper test.

## 11–12 December 2026: animals at night

**Goal (my idea):** recognise the animal's shape, name the species, and later warn when
it's approaching; in the HUD, show the animal brighter.

**Done:** trained a 7-class animal detector (deer, wild boar, fox, hare, dog, cat, other)
on camera-trap photos, many of them infrared at night. Whole camera spots were kept apart
for testing. Colab's free GPU ran out at epoch 27, so I saved the checkpoint and continued
the next day on another account up to epoch 60. Outlines come from MobileSAM.

| At night (unseen camera spots) | Found | Right species |
|---|---|---|
| Deer (27) | 74% | 70% |
| Fox (38) | 100% | 97% |
| Cat (24) | 96% | 50% |
| Hare (25) | 52% | 36% |
| Wild boar | only 1 test example: not measurable | |

**What I learned:**
- Deer and foxes work well at night. Small or similar animals get mixed up, but "an animal
  is there" is found much more often than the exact name.
- The outlines follow the real shape (legs, head, tail) on clear animals.
- Wild boar is the gap: almost all boar photos come from one or two camera spots.

**Next:** more boar and roe-deer data (ideally thermal, from roads), then the
"approaching" warning on video.

## 12 December 2026: combining both cameras, and a calm alert threshold

**Goal:** my "use every source" rule, tested: merge thermal and normal-camera detections of
the same moment, and find the alert threshold for a calm HUD (few false alarms).

**Done:** late fusion on the FLIR pairs (overlapping boxes merged, scores combined), then
nearby people found at fixed false-alarm budgets.

| Night, ≤ 0.2 false alarms per frame | Nearby people found |
|---|---|
| Normal camera | 51% |
| Thermal | **82%** |
| Both combined | 82% |

**What I learned:**
- At night, thermal carries the system. The camera catches about 1 in 4 of thermal's misses
  but adds its own false alarms, so overall it's a draw. By day, combining helps a little.
- A calm HUD is possible: thermal at a threshold of about 0.6 keeps false alarms at or
  below 0.2 per frame and still finds 82% of nearby people.

**Decision:** thermal leads at night; the camera is the backup. Next: confirm objects over
several frames, so single-frame false alarms never reach the driver.

## 12 December 2026: the main rule

**My rule:** Night Confidence is for **full darkness, where human eyes alone are not
enough**. We can train on as much data as we like (day, dusk, city), but every result is
judged by how it works in the dark, and nothing may make it worse there. Day numbers are
only background; the main story shows night results only.

**Next:** measure the darkest scenes on their own (no streetlights), because most of our
night test images are lit city streets.

## 12 December 2026: the darkest scenes

**Why:** my main rule says full darkness comes first, but most "night" test images are lit
city streets.

**Done:** sorted the 2,000 BDD100K night images by how much of the road area is lit and
compared the darkest third with the rest.

| Nearby people found (normal camera) | Darkest | Middle | Brightest |
|---|---|---|---|
| Original model | 49% | 53% | 62% |
| Day + night model | 58% | 60% | 69% |

**What I learned:**
- The camera gets worse exactly where my product is needed: in the dark.
- Night training still helps in the darkest third, and adding day and dusk images did not
  make the dark scenes worse. The rule holds.
- The thermal test data (FLIR) has no truly dark roads, only lit streets. Thermal looks
  equally good day and night (it sees heat, not light), but that is not yet a measurement
  on dark roads.

**Next:** a thermal + camera dataset with truly dark roads (KAIST or LLVIP).

## 12 December 2026: darker roads and a new thermal camera (KAIST)

**Goal:** test thermal where my product matters most, in the dark, and on a thermal camera
it has never seen.

**Done:** KAIST multispectral night drives (Korea): 796 frames, thermal + normal camera of the
same moment, improved labels from the research community. Split by how lit the road is.

| Nearby people found, ≤ 0.1 false alarms per frame | Darkest third | All night frames |
|---|---|---|
| Normal camera | 20% | 43% |
| Thermal, FLIR-trained | 43% | 54% |
| Thermal, two models combined | **60%** | 55% |
| Thermal ×2 + camera | **62%** | **59%** |

**What I learned:**
- In the dark, the camera collapses and thermal finds about 3 times as many people.
- A model trained on one thermal camera can get *worse* on another one. Combining it with
  an untrained model fixed most of that. So: train on several thermal cameras, and keep
  combining sources.

**Next:** train thermal on FLIR + KAIST together; update the pitch deck with all the numbers.

## 12 December 2026: pitch deck updated with the measured results

Three new slides after the stress test: "Measured, not claimed" (49% for the camera on the
darkest roads, 3× more with thermal on dark roads, 93% with thermal trained on thermal, 82%
at 40–60 m), "Where eyes fail" (the KAIST dark-road and distance charts) and "Animals at night"
(deer 74%, fox 100%, outlines, wild boar still untested). The billboard-filter, prototype and
next-step slides now match what the measurements showed.

---

## 12 December 2026: how early must the warning come at 100–120 km/h?

**Goal:** my target: find and warn early enough to slow down safely at 100–120 km/h.

**What we did:** worked out the warning distance needed (speed × reaction time + braking distance).
For older drivers I used 2.5 s reaction and firm, calm braking: **191 m at 100 km/h, 257 m at 120 km/h**.
Then measured how many pixels a person must have to be found: 311 night thermal frames shrunk up to 6×
(6,186 people from 5 to 200+ px tall), calm false-alarm level.

**Result:** about 20 px tall → 3 in 4 found in a single frame; 14 px → 1 in 2; under 10 px → almost
nothing. Running the thermal model on a 1280 px enlarged image helps small people a lot (32% → 51% at
14–20 px). Turned into lenses: a wide 640×512 thermal camera reaches only about 65–95 m. For 250 m we need a
12° tele thermal view (pointed along the road with map + GPS on curves) or a 1280×1024 thermal sensor
with a 24° lens. Radar can tell thermal where to look.

**Limits:** shrinking doesn't imitate rain, fog or warm summer nights. People only, not deer yet.

**Next:** confirm objects over several frames on real video, to see how much earlier a steady warning comes.

---

## 12 December 2026 (afternoon): simulated approach at 120 km/h

**Goal:** see when a steady warning comes on, when the car drives towards a person at 120 km/h.
I couldn't find real thermal video with people 250 m away (the ZUT dataset exists, but it is about 30 GB a part).

**What we did:** built the approach from 48 real night thermal frames: each frame shrunk step by step as if a
tele thermal camera (640×512, 12° lens) drives from 250 m towards the person, 15 frames a second, with the
sensor noise added back. The warning only turns on when the person is seen in 3 of the last 5 frames.

**Result:** steady warning at a median of **231 m** (1280 input). 77% of people warned by 190 m, 90% by 150 m,
96% by 100 m, and once on, the warning stays on 99% of the time. That's enough for a calm stop at 100 km/h for
most people, and for hard braking at 120 km/h for 3 in 4.

**Also:** the prototype (`night_confidence_demo.py`) now uses the same rule by default: a hazard frame only
appears once the object was seen in 3 of the last 5 frames, and stays while it is seen at least once in the last 5
(`--steady 1/1` switches it off).

**Limits:** it's a simulation: grey border instead of a real far scene (so false alarms can't be measured), a person
standing still, a straight road, no rain or fog. Real thermal driving video is the next check.

---

## 12 December 2026 (afternoon): first test on real German night drives (ZUT)

**Goal:** test the steady-warning rule on real video, not a simulation.

**What we did:** I downloaded the Germany part of the ZUT FIR ADAS dataset (20 GB). The model ran on my own
laptop, straight from the zip, on the three night drives: Berlin and Berlin → Szczecin, 110 minutes, 19,727 thermal
frames, 8,211 people. The camera is new to the model (320×240, frosty November nights).

**Result:**
- With the steady rule (seen in 2 of 3 frames), 68% of people got a warning, and 9 in 10 of those within 1 s of
  first being visible.
- The new camera drops single-frame finding to 59% (93% on FLIR). Same lesson as KAIST: train on several thermal cameras.
- False steady warnings: 8.6 per 10 minutes at the calm threshold, too many for a calm HUD, and 1.4 at a stricter
  one. Looking at examples: mostly posts, poles and car parts, plus a few real people that weren't labelled.
- People in this data are only passed below 50 km/h, so it can't test 120 km/h.

**Next:** train thermal on FLIR + KAIST + ZUT together, then test these drives again.

---

## 12 December 2026 (evening): thermal trained on two cameras

**Goal:** fix the "new camera" problem from the Korean and German tests.

**What we did:** cut a small training set from the German data on my laptop (Hamburg drives), trained YOLOv8s in
Colab on FLIR (USA) + ZUT (Germany) thermal images (my first Google account was out of free GPU, so I used the second).
Then tested on the Berlin nights (laptop) and on the Korean KAIST camera, which the model never saw.

**Result:**
- **Unseen Korean camera, darkest scenes: 43% → 80% of nearby people found** (all night frames 54% → 74%), at a
  calm false-alarm level. Training on two cameras made it work on a third.
- Berlin nights: 72% of people warned (was 68%) with fewer false warnings (7.2 vs 8.6 per 10 min). Small step,
  because the German training drives were daytime with few people.
- The original US camera didn't get worse (93%).

**Still open:** false warnings from posts and poles in the city.

---

## 12 December 2026 (evening): videos for Dad, and the in-car experience

**What we did:**
- A 68-second "what we built so far" video from the real test footage (camera vs thermal on dark roads, the Berlin night
  drive with steady warnings, the 120 km/h warning distance, animals), in English and Telugu for my dad. Private,
  because it uses research-dataset images.
- Checked what production cars do: BMW and Audi night vision recognise people at about 100 m (their manuals), while
  120 km/h needs about 190 m or more. Our simulated 231 m with a zoom thermal view is the interesting gap.
- A 31-second concept video of the actual experience: real dark-country-road footage seen through a windscreen,
  first without, then with Night Confidence (gently lifted view, an amber frame around a deer at the roadside from
  150 m, a small HUD with speed and "Deer at the roadside"). The deer and the HUD are added and the video says so.
  English and Telugu. Script: `concept/make_hud_experience.py`.

**Next:** my dad's feedback on the videos.

---

## 12 December 2026 (night): back to the original idea, the day layer

**Goal:** the idea I started with: at night, show the road as it looks by day, faintly (40-50 %), with tonight's
real objects kept sharp. Smooth like a game, not an animation.

**What we did:** found a public set with the same Oxford street driven at night and the next morning, with exact
camera poses and depth. Matched each night frame to the day frame of the same spot (SuperPoint + LightGlue + PnP),
re-projected the day image into the night camera with depth, rendered in-between frames for smooth 30 fps, and
blended the day layer at 42 % on the static scene only (day cars, people and sky masked; night cars kept).

**Result:** a 34-second video of a real night drive with the daytime street faintly visible. Geometry lines up well
(buildings, kerbs, road markings). Still rough: smearing close to the car where depth is missing, some ghosting.

**Next:** see what the user thinks; then fix the near-field smearing and think about running it live.

---

## 13–18 December 2026: simulator runs 1–4, and one goal
**Goal:** check in a driving simulator (CARLA, Town07, 70 and 100 km/h) when the eye sees a person at night versus when the system warns.
**Done:**
- Every frame rendered at night and by day from the same spot; day layer (28%), runway lights to stopping distance, amber frames; VR 3D video.
- 56 people over 10 drives. Eye alone: 5 seen, **0 early enough to stop** (2.5 s reaction, 3.4 m/s² braking). Perfect detector: 16 in time,
  which is every person who came into view far enough ahead; the other 40 appeared from behind bends and barns.
- Normal low-light camera + YOLOv8: 1 in time (median 27 m). Adding a narrow 30° long-range camera: 4 in time (median 35 m),
  false frames 8.9 → 3.8 per minute. The long-range camera often saw people at 107–140 m, but my tracker dropped the small boxes;
  fixed (centre matching, 3 of 5 frames), tested on a simulated far target.
**What went wrong / what I learned:** the sensor matters more than the display. Prior work is closer than I hoped:
Lynred (arXiv 2410.04928) set thermal camera requirements for 60 km/h; the EU JRC (Donà et al., TRR 2025) measured thermal detection
up to 150 m (about 15 px tall) and simulated the safety benefit on rural roads, finding the high-resolution thermal camera clearly
better mainly at higher speeds. What they do not seem to model: road shape and line of sight, and a human-eye baseline.
Colab's free limit stopped runs twice; moving between Google accounts via Drive was clumsy.
**Decision:** one goal. Find out how many pedestrians *any* forward sensor can warn in time at 100–120 km/h on real road shapes at night
(the line-of-sight ceiling), and how much of that ceiling headlights, a normal camera and a thermal camera reach. Proven with many drives
and error bars, failures reported. Dropped: VR, day-layer polish, concept videos, posting before the final figure.
Runs are now GitHub-only (save points on ckpt/<run>, results on main), so any Google account can continue a run.
**Next:** run 5 (20 drives on Town07, Town04, Town06, per-frame logs); offline speed sweep with bootstrap error bars; thermal model from
the measured FLIR "detection vs pixels" curve, checked against Lynred's and JRC's published ranges.

## 18 December 2026: run 5 and the first headline result
**Done:** first GitHub-only Colab run (20 drives, 3 maps, 98 roadside pedestrians in view): saved after every drive to
ckpt/run5, finished on main, branch deleted. Offline analysis with a speed sweep and 95% bootstrap error bars over drives.
**Result:** at 100 km/h (191 m needed) only 38% [21–56] of pedestrians were ever in sight early enough for any sensor;
a thermal camera modelled from the real FLIR pixel curve reached 35%; the measured low-light camera and the eye 0%.
At 70 km/h: 67% / 65% / 33% / 0%. Above ~90 km/h the road's shape limits warnings more than the sensor does.
**What went wrong / what I learned:** "in view" in run 5 meant at least 4 px in the wide camera, so people beyond ~300 m
did not count (limit under-measured above 110 km/h); the thermal model assumed people inside the lens; error bars wide;
a start whose road was too short fell back to the same replacement road every time (no duplicates in run 5, fixed for run 6).
**Decision:** run 6 = 50 drives with ray-cast line of sight and each person's direction; analysis skips duplicate roads.
**Next:** run 6 on Colab (about 7 hours, 2–3 sessions); then real German rural road geometry from OpenStreetMap.

## 19 December 2026: run 6, 50 drives
**Done:** 50 drives on 3 maps finished overnight over GitHub save points (one GitHub connection drop mid-run; retries added).
243 roadside pedestrians in view. Each person's direction logged; line of sight ray-cast every frame.
**Result (100 km/h, 191 m needed):** line-of-sight limit 36% [26–47] (run 5: 38%, so it replicates); best thermal setup
(1280 px 50° + 640 px 12°, modelled on the real FLIR curve) 25% [16–34]; single 640 px 12° lens 21%; normal low-light camera 1%;
eye 0%. At 70 km/h: 67 / 58 / 43 / 28 / 0%. Every thermal miss among people in sight was off to the side (median 29°),
mostly around bends. To warn 90% of the warnable people at 100 km/h a thermal camera would need about 2,100 px across ±27°
(20 px on a person at 191 m); the cameras in the published work are 320–640 px wide.
**What went wrong / what I learned:** the ray test alone is not trustworthy: it called 35k rendered moments "blocked"
(invisible collision shapes). "In sight" is now rendered OR ray-reached. Results are simulator roads, a model thermal camera
and a simple eye check, all stated as such.
**Next:** real road geometry (OpenStreetMap + elevation) for the line-of-sight limit; write-up draft with this figure.

## 19 December 2026: line of sight on real roads
**Done:** six rural NRW regions (8 x 8 km each), real main roads from OpenStreetMap, real ground, trees and buildings from
the state's 1 m laser height models (DGM1/DOM1). 1,003 pedestrians on 137 km of road, outside towns as in traffic law.
Method tested first on artificial terrain with known answers (straight road, crest, bend through forest, canopy over road).
**Result (100 km/h):** line-of-sight limit 63% [51–73] over all regions, best thermal setup 55%. By landscape: flat Münsterland
80%, Niederrhein 68%, Sauerland 56%, Eifel 39%, Weserbergland 37%, Bergisches Land 26% (only 19 pedestrians). At 120 km/h: 49%.
**What went wrong / what I learned:** the simulator roads were too pessimistic (36% at 100 km/h), so real roads were essential.
Three rule mistakes before the result was usable: rural judged by one midpoint per road piece (run 1 kept almost nothing),
"town" = any 3 buildings (run 2 cut roads at every farmstead), and a crash when a pedestrian is never in sight. Final rule:
outside OSM settlement land (+25 m), like "innerorts". The finding changed: terrain decides; hill country allows about half of
what flat land allows at the same 100 km/h limit.
**Next:** more regions per landscape type for tight flat-vs-hilly error bars; check the thermal model against Lynred / JRC.

## 19 December 2026: 17 real regions, terrain measured
**Done:** realroads4: 17 rural NRW regions (8 x 8 km), 2,631 pedestrians on 124 routes. Terrain measured per region from the
laser ground model (mean slope, relief, tree/building share), no hand labels.
**Result (100 km/h):** all regions 65% [59–71]; flatter half (slope <= 13.6%) 78% [74–83]; hillier half 36% [28–45].
Rank correlation slope vs limit over 17 regions: -0.82. At 120 km/h: 67% vs 24%. The best thermal setup stays below the
limit, most clearly in hills at 120 km/h (16% vs 24%).
**What went wrong / what I learned:** nothing new broke; the earlier six regions came out the same. Some hilly regions are
thin (Bergisches Land 19, Rureifel 40 pedestrians on 1 route), so the per-region bars there are wide; the halves are solid.
**Next:** thermal model check against Lynred / JRC; write-up draft around the two figures.

## 19 December 2026: thermal model checked against published field tests
**Done:** compared our detection-vs-pixels curve (real FLIR night data) with JRC (Donà et al. 2025: >80% confidence up to 120 m,
~15 px at 150 m, so ~19 px for 80%) and Lynred (Jobert et al. 2024: QVGA 90 m, VGA 140 m at 80%, so ~9–12 px for a 37° lens).
Our curve is more pessimistic (51% at 19 px, 23% at ~12 px). Re-ran the thermal part on all 2,631 real-road pedestrians with
detectors needing 1.4x (JRC-like) and 2x (Lynred-like) fewer pixels.
**Result (100 / 120 km/h):** the line-of-sight limit does not depend on the detector (65% / 53%). A single narrow 12° lens stays
at 55% / 43% whatever the detector: it is limited by its field of view on bends, not by pixels. The wide 1280 px + narrow 640 px
pair rises from 59% / 42% (our curve) to 64% / 51% (Lynred-like): with a good detector it almost reaches the limit.
**What I learned:** the "~2,100 px needed" claim only holds for our conservative detector; with a Lynred-class detector about
half that, i.e. today's 1280 px cameras. The robust sensor message is field of view: one narrow long-range lens misses people
on bends. Claims in the write-up must follow this.
**Next:** write-up draft.

## 19 December 2026: literature check
**Done:** targeted search per claim (LITERATURE.md). Sight distance from LiDAR is an established road-engineering method
(Castro, Gargoum, El-Basyouny, Gouda and others); AV sensors on curves/crests were studied (Khoury 2019; Gouda et al. 2021,
ray casting in LiDAR with sensor frustum, "automated speed"); thermal pedestrian detection by Lynred and JRC.
**What I learned:** our method is not new and "narrow lens misses bends" is known as a principle. Not found anywhere: the
share of roadside pedestrians warnable in time vs speed on real roads at night, the state-wide terrain comparison
(78% vs 36% at 100 km/h) from free 1 m data, and the open combination with eye/camera/thermal. Positioning: application study.
**Next:** write-up with this positioning; read the Gouda 2021 and Donà 2025 full texts before submitting.

## 19 December 2026: Read the two closest papers in full
**Goal:** Make sure nobody already published our real-roads result before we write the paper.
**Done:** Read Gouda et al. 2021 (Automation in Construction) and Donà et al. 2025 (TRR, JRC + Lynred) via RWTH access.
Gouda: 18 km of two Alberta highways, car-mounted laser scans, 0.38 m object on the lane, AV sensor set, safe speed per spot.
Donà: standing cars on a flat test site, pedestrian crossing, thermal QVGA/VGA, detection to ~150 m, simulated braking.
**What went wrong / what I learned:** Neither covers roadside pedestrians, real curves and crests at night, or regions and terrain.
Our novelty holds. Two corrections: the JRC detector reaches >80% confidence at ~16 px (not ~19), so it is closer to our 2x
sensitivity case; and airborne data can miss obstacles under trees (Gouda's point), which must go into our limitations.
**Decision:** Cite both; add an independent second line-of-sight check (Gouda validated theirs within 2%).
**Next:** Second line-of-sight method on a sample of cases, then start the paper write-up.

## 19 December 2026: Real night crash sites (run crashes1 built)
**Goal:** Close the biggest weak point: our pedestrians were placed evenly along roads, not where people are really hit.
**Done:** New code tests the same line of sight at real crash spots from the Unfallatlas (NRW 2019-2025, pedestrian, darkness,
rural main road, outside towns, up to 500 sites), from both directions and both road edges, with same-road control spots 150 m
before and after. Tested offline (crest, towns, junctions, resume after a stop). Runs on Colab CPU, saves to GitHub every 25 sites.
**What went wrong / what I learned:** The crash data has no urban/rural field and no road type, so both come from OpenStreetMap,
with the same rules as realroads4.
**Decision:** If the flat vs hilly gap does not hold at real crash sites, we report that and narrow the claim.
**Next:** Run crashes1, then the second line-of-sight method, then the write-up.

## 19 December 2026: crashes1 results (real night pedestrian crash sites)
**Done:** 11,317 NRW pedestrian crashes in darkness (2019-2025); 898 on rural main roads outside towns; 500 drawn at random;
198 usable (302 dropped: the approach ran through a town or the road was too short, mostly crashes near town edges).
**Results at 100 km/h (perfect sensor, line of sight only):** 69% [64-74] of real crash sites could be warned in time
(17-region estimate with evenly placed people: 65% [59-71]; the two agree). Best thermal pair 63%, single 12 deg lens 60%.
Crash spots vs 150 m before/after on the same road: -2.6 points [-8.5 to +3.3], so crash spots are NOT more hidden than their road.
By slope around the site: 82% (0-2%), 71% (2-4%), 64% (4-8%), 67% (8-13.6%), 52% (>13.6%, only 18 sites). Flatter half 76% vs
hillier half 62%.
**What went wrong / what I learned:** The terrain effect is real but smaller at crash sites, because most real night pedestrian
crashes happen in flat-to-moderate land (median local slope 3.7%; only 18 of 198 sites are as steep as our hilly regions).
The headline "hilly = about twice as bad" describes the steep regions only and must be narrowed. Town-edge crashes are not covered.
**Decision:** New headline: about 1 in 3 real night pedestrian crash sites on rural main roads are hidden by the road itself at
100 km/h, so no forward sensor could warn in time there; worse on steeper ground.
**Next:** Second line-of-sight method, then the write-up.

## 19 December 2026: loscheck1 results (second method + trees over road)
**Done:** 100 random crash sites, 716 cases, every sight line checked again with an exact cell walk, and once with every tree
canopy over the road counted as blocking.
**Results:** Method A vs exact method B: 99.8% of frames agree, first-sight distance differs by 0.4% on average (Gouda et al.
reported 1.8%); at 100 km/h 72.9% vs 72.6%, 2 of 716 cases flip. The method is solid.
Worst case (canopy over the road blocks): 100 km/h drops from 73% to 32% [25-39].
**What went wrong / what I learned:** The method is not the risk; the data is. Airborne laser data cannot see under trees, and
whether we treat the canopy over the road as open or closed changes the answer by 40 points. Our 5 m corridor may also hide real
obstacles at the verge (bushes, hedges). The truth is somewhere between 32% and 73%.
**Decision:** Do not publish a single number until this is narrowed. Options: NRW laser point cloud (sees under trees) on a
sample, and a Street View check of cases where A and C disagree.
**Next:** Decide how to narrow the canopy uncertainty.

## 19 December 2026: pointcloud1 results (trees over the road, measured)
**Done:** 40 random crash sites, NRW laser point cloud (all returns). At 100 km/h: A (see under every canopy) 65% [51-78],
D (point cloud) 73% [62-82], C (every canopy blocks) 30% [19-43].
**What I learned:** Under the crowns over the road the view is mostly open, so the worst case C is ruled out. D is slightly above A
because leaf-off scans see the ground through forest but rarely hit trunks, so D is optimistic on bends through forest.
**Decision:** Keep method A as the main number (about 2 in 3 warnable at 100 km/h, 1 in 3 hidden), report C as ruled out and D as
an upper check. Street View check still to add.

## 22 December 2026: Three more states ready (Thüringen, Sachsen, Niedersachsen)
**Goal:** Test whether the NRW result holds elsewhere in Germany.
**Done:** Download addresses for 1 m ground and surface models found for all three states; one notebook for all of them
(realroads/study_states_colab.ipynb). A self-test on 8 real road tiles runs before each long run and stops if the data looks wrong.
**Open:** Niedersachsen's surface-model list address is inferred from the ground-model one and is only proven when the run starts.
**Next:** Run study_TH, then study_SN and study_NI; read study1 (NRW) when finished.

## 22 December 2026: Wide literature search, and our headline was too strong
**Done:** Searched six directions in English and German; read three key sources; recomputed crashes1 for four braking cases.
**What went wrong / what I learned:** "1 in 3 sites hidden from any sensor" holds only when a DRIVER is warned. A car that brakes itself
needs 62-91 m at 100 km/h instead of 191 m, and the road allows that at 92-97% of the sites.
**Decision:** New question for the paper: warn the driver or brake the car? No post with the old claim.
**Next:** Read Liu 2026, Utriainen 2020 and Hall 1981 in full; run who_brakes() on study1.

## 22 December 2026: Liu 2026 and Utriainen 2020 read in full
**Done:** Replaced our guessed reaction and braking values by published ones; added the case where the car reacts only when the person steps
onto the road.
**Learned:** Novelty holds: neither paper has night pedestrian crash sites. Three limits, not one: the road limits a warned driver (67-82%
at 100 km/h), hardly limits automatic braking (94%), and nobody can stop for a person stepping out from the near edge (0.7 s) unless the
intention is known earlier.
**Next:** Same tables from study1 (NRW, all sites) when it is finished.

## 22 December 2026: back to the original idea, day view version 2
**Why:** the road study had drifted away from the idea this project started with: night driving that looks like day.
**Done:** new day view on the Oxford drive (32 s). The street comes from daytime photos of the same street; cars, bikes and people come from
tonight's camera. Clean depth (Depth Anything V2 fitted to stereo) instead of holes, the morning's cars removed (LaMa), full daylight instead
of a 42 % blend, people moved along their own motion between frames. Code: daylayer/v2.
**What went wrong / what I learned:** the detector lost a cyclist in single frames, and in a day view a missed person *vanishes*. Now everything
seen is remembered for up to three frames, using past frames only. In 9 of 52 frames with someone in memory, the detector alone had mostly lost them.
**Limits:** one street, recorded and processed offline (not live), lit city street, some smearing beside parked cars, invented pavement where the
morning's cars stood, not tested with drivers.
**Prior work found today:** Honda patent JP7966376B2 (filed March 2025, published December 2026) claims projecting a daytime recording of the
same scenery at night; Daydriex (Applied Sciences 2021) turns night frames into day with street view hints and asked 30 people how natural it looked.
So the basic idea is not new.
**Next:** make sure nobody can vanish from the day view, and measure it.

## 22 December 2026 (morning): study1 finished, all of NRW
845 usable night pedestrian crash sites and 1,466 random spots on the same kind of roads.
- **At the legal speed limit** the road itself gives a cautious warned driver enough distance in 87.4 % [85.7-89.0] of cases, automatic braking 97.4 %.
- **At 100 km/h** it is 58.4 % and 89.9 % (typical braking driver 75.2 %).
- **Headlights are the shorter limit:** with a 60 m headlight reach, in 83.6 % of cases at the legal limit the road is open far enough but the
  headlights are not. At 80 m reach that drops to 32.0 %, so the result depends strongly on headlight reach.
- **Crash places are not more hidden than other places:** odds ratio 0.86 [0.58-1.29], p = 0.47. Hidden bends and crests do not explain where these crashes happen.
**Meaning:** seeing beyond the headlights matters more than the shape of the road. That supports the night-view idea, but does not prove it saves lives.
The 198-site sample had been more optimistic (67 % and 94 % at 100 km/h); these full numbers replace it.

## 22 December 2026: Thuringia confirms NRW, road study closed
80 usable crash sites and 741 random spots. At the legal limit the road leaves a cautious warned driver enough distance in 86.9 % [80.9-91.9] of cases
(NRW 87.4 %), automatic braking 97.5 % (NRW 97.4 %). Road open but 60 m headlights too short: 85.0 % (NRW 83.6 %); with 80 m: 60.0 % (NRW 32.0 %).
Crash places were less hidden than random spots here (odds ratio 0.24 [0.09-0.64], only 80 sites); NRW showed no difference.
The road study is closed as background for the day view. No more states needed. Day view v2 rated about 45 % of the goal by Dileep.

## 22 December 2026: day view version 3, seen from above and behind the car
**Done:** a 29 s film: dark street, then daylight, then the camera rises out of the car. Street from real daytime photos, people and bikes cut from
tonight's camera, 29 parked cars measured with the stereo camera and drawn as plain 3D cars. Code: daylayer/v3.
**Check:** of 255 clear car sightings by the detector, 254 overlap a drawn car. This compares the view with the detector, not with the truth.
**What went wrong:** the first render hid the cyclist behind a drawn car for about two seconds. People are now always drawn last, on top.
**Limits:** offline; car positions are refined with later frames; every car has the same shape and faces the same way; smeared walls and kerbs at the
edges; the cyclist and the parked motorbike disappear once they leave the front camera's picture, although they are still beside the car.
**Related:** Tesla Reality View (FSD v15, November 2026) shows a live AI-generated view from a virtual camera; owners report missed and invented objects.
**Next:** remember people after they leave the picture, then count misses against hand-made labels.

## 22 December 2026: day view version 4, the driver's eyes and a temporary memory
**Dileep's idea:** like our GitHub runs, keep a temporary save while something is going on and delete it when it is finished. Here: remember a hazard until
it is no hazard. Colours like a parking sensor, and every driver chooses when they start.
**Done:** a view about 156 degrees wide around the driver's head, made from front-camera photos taken a little earlier. Real pictures while the camera sees
something, a see-through ghost or a plain drawn car when it no longer does. For every moment: how soon could car and cyclist reach the same spot if he swerved?
At the normal setting (yellow 5 s, red 3 s) he turns red at about 8 s, becomes memory at about 14 s and is deleted at about 21.6 s. Red cannot be set below 2.5 s.
**Limits:** where the cyclist is after the camera loses him is a guess and cannot be checked with this recording. One cyclist, one street, offline.
The swerve and speed limits in the calculation are my assumptions. Danger colours cover people only, not cars. Car edges still break up near the picture border.
**Next:** a recording with side cameras, so the guess can be checked against the truth.

## 22 December 2026: version 5, smooth transitions, and a way to check the memory
**Done:** cars no longer break up or turn into drawings when they leave the camera. The last full picture of each car is laid on its measured 3D shape and
stays there. The cyclist fades from live to memory before the camera loses him completely. Colours warn at once but calm down slowly. Softer head turn.
**Found:** the full Oxford RobotCar dataset has the same drive (2015-09-01-21-44-08) with left, right and rear cameras (180 degree lenses). Our small copy only
had the front one. By time, our cyclist falls into part 4: 2015-09-01-21-44-08_mono_left_04.tar (2.53 GB). Needs a registration by Dileep.
**Test planned:** give the memory only the front camera, then compare its guess with where the left camera really saw him.
**Still weak:** blurred side walls, a few leftover scraps, car shapes are generic so pictures stretch on them.
Night Confidence stays an independent project, not affiliated with any car maker.

## 22 December 2026: night brightness, a withdrawn dataset, and the first real test of the memory
**Brightness (Dileep's point):** full daylight in front of the eyes at night is too much. New start setting "night comfort": 17 % of the light of the old day view and
less than the night camera picture itself, walls and sky dimmed most, warmer colours, cyclist brighter than the street. Adjustable. Numbers are relative to
the screen's white; real brightness depends on the display and was not measured.
**Correction:** Oxford withdrew the RobotCar dataset on 22 October 2026, reason not stated. I had recommended registering there without noticing. Until Oxford
answers, our Oxford pictures stay private and are not used for a paper or a pitch.
**Memory test:** PandaSet, people labelled all around the car, memory gets only what a front camera would see (with simulated noise).
- First memory, 102 people, 103 drives: bad. 2 s after losing them it was 3.0 m off, worse than keeping the last place (1.6 m). It was built around one cyclist.
- Improved memory (no assumed direction, notices standing people, area grows with doubt), settings chosen on half the drives, then the other half once:
  2 s after, 41 people: 1.6 m off instead of 2.9 m; person truly inside the marked area 95 % [92-100] instead of 49 % [29-57].
- Walking people: 1.7 m, last place 2.3 m. Standing people: 1.3 m, last place 0.8 m, so for them simply keeping the place is still better.
- Nobody within 2 m of the car was deleted, but only 1 person in the test half came that close, so this says little about safety.
**Limits:** marked area is large (about 42 m2 after 2 s), almost no cyclists, no detector run. The viewer still uses the first memory.

## 22 December 2026: eye tracking, and the same streets by day and by night
**Dileep's idea:** track where the driver looks; if he misses a hazard, guide his eyes there; once he has seen it and the system is sure people are safe, calm down.
**Done:** in the viewer the pointer plays the driver's eyes (or a simulated driver does). An arc beside the eyes and arrows point to what was missed. After 0.3 s of
looking the alert goes quiet, only if the danger has not grown. It returns after 3 s without a look, when the danger grows, or when someone turns into memory.
When the car could not stop in time it never goes fully quiet. No real eye tracker yet. The 0.3 s, 3 s and 3 degrees are my assumptions.
**Why not just "he looked, so it is fine":** drivers can look at someone and still not notice him ("looked but failed to see").
**Not new on its own:** gaze guidance was tested in a driving simulator in Luebeck around 2010-2012 (fewer collisions, small groups); patents such as
DE102022213147A1, US10336323B2 and US9505413 change or time warnings by gaze. Not found in these searches: gaze combined with a day view and a memory of people the car itself lost.
**Found:** PandaSet drove the same San Francisco streets around 19:00 (daylight) and again around 22:00 on 10 May 2019. Best pairs night/day: 070/032, 072/039, 063/012,
067/027, 073/041. Pictures are 1920x1080, licence CC BY 4.0. This replaces the withdrawn Oxford data for the demo.

## 22 December 2026: new GitHub front page
**Done:** the front page now describes the project as it is today: day view, temporary hazard memory, time-to-conflict colours, gaze-aware alerts and night-comfort
rendering, each with its status. New drawings for the system, the four alert steps and the progress, and a chart of the memory test. Older results are shorter and link to
their own documents. Outdated limits and next steps are replaced.
**Left out on purpose:** Oxford pictures (dataset withdrawn) and new pictures from other datasets.

## 22 December 2026: San Francisco, the first public film of the full idea
**Done:** a 39 s film with everything together on one real street: day view, night brightness, temporary memory, colours and eye guidance.
The street comes from five daytime cameras (about 7 pm), the people and cars from the same evening (about 10 pm). Laser distances make the street much cleaner than before.
**Checked against the truth:** people found by a detector in the front camera only. 1 s after losing them the memory is typically 0.45 m off (10 people), keeping the last place 1.33 m.
All were inside the marked area. One drive only, and the distance setting was changed after looking at this drive.
**What went wrong on the way:**
- The stored positions of the daytime cameras were up to about half a metre off. Found because laser points of a lamp post did not sit on the post.
- The white car beside us was missing from the day view. The detector could not recognise it so close; a smaller picture solved it.
- A first memory result ("34 cm after 1.5 s") was wrong: the dataset's label had ended and my check kept using the last position. Fixed by joining the two labels of one person and never extending a label.
- The memory still assumed rough stereo distances and was worse than keeping the last place (2.14 m against 1.39 m). With the laser's real accuracy it is better.
**Rule changed for this film only:** Dileep allowed San Francisco pictures on GitHub, with credit and with heads and plates blurred.
**Still weak:** bent lamp posts, smeared trees and parking area, one short street, not live, eyes simulated.

## 22 December 2026: memory test on all drives, rules first
**Dileep:** San Francisco film rated 61 %.
**Set up:** a test of the memory with a real detector on all 103 PandaSet drives. 53 practice drives, 50 exam drives that stay sealed until the memory is final.
The rules and the pass mark are saved before the run: daylayer/memory_live/PROTOCOL.md. Colab notebook: memlive_colab.ipynb.
**Already learned:** on the film street the simple rule "he keeps walking straight on" (0.21 m after 1 s) beats our memory (0.45 m). On one practice drive in daylight
(45 people) they are equal: 0.40 m and 0.42 m, last seen place 0.85 m. So beating the last place is not enough; the memory must also hold against "straight on".
On that drive 38 of 54 people who left the picture nearby were remembered at all; 16 were missed.

## 22 December 2026 (evening): the memory passed its exam
**Run:** memlive1 on Colab found the people in all 103 drives. The last step stopped because the download site blocked too many requests; it needed only labels, so it was finished here. Nothing was lost.
**Practice (53 drives):** the film memory was 0.37 m off after 1 s. It braked people too much and mixed up neighbours. New version: 0.23 m, 121 instead of 104 of 145 people remembered.
**Exam (50 sealed drives, once, after everything was saved):** 0.22 m, last seen place 1.07 m, "straight on" 0.23 m, all 105 people inside the marked area. All three pass marks reached.
**Not solved:** in the dark only 6 of 24 people nearby were remembered (by day 83 of 112), and only 3 of the 105 scored people were in the dark. The memory is good; seeing people at night is the bottleneck.
**Next:** thermal camera, because our own test found 93 % of nearby pedestrians at night with it, against 61 % with the normal camera.

## 22 December 2026 (night): the thermal camera joins the day view
- **Why:** the memory passed its exam, but in the dark there was often nobody to remember.
- **Film:** a dark road in Seoul. Normal camera: the two people found in 0 of 83 pictures. Thermal: 68 of 83, from about 65 m. The day view shows them standing on the pavement. Private film, because the recordings carry no clear permission to publish.
- **Fair count on 10 other night drives, 377 people:** normal camera 37 %, brightened 44 %, thermal 63 %. Between 30 and 60 m: 24, 34 and 68 %.
- **Weak:** rain (0 % and 4 %), and close by thermal did not help. Few drives, wide ranges.
- **Found on the way:** the thermal camera is tilted about 3 degrees and the calibration file does not list it. One "night" drive was really a sunny day under a bridge; it was removed and this is written in the rules file.

## 23 December 2026: rain learned, and a street with many people
- **Rain run:** night rain 4 % before, 64 % after training with rain. The control without rain found 0 %. On dry nights the new detector alone is worse (54 % against 73 %), so old and new work together: rain 60 %, dry 72 %, all 71 %. Together was decided after seeing the result. Three rain drives only.
- **Mistake on the way:** the save file was 112 MB and GitHub takes at most 100. It is now saved in pieces. The small test before had no such limit.
- **Film:** thermal film rated 66 % (blurry, too few people). New one: bus stop and crossing, up to six people, sharper day pictures, a real 2-second gap covered by the memory.

## 25 December 2026: rain, headlights and radar
- Crossing film rated **70 %** (45, 50, 61, 66, 70).
- **New recordings:** Hamilton, Canada, night rain, with radar, free to use and show (CC0).
- **Film:** a cyclist lost in headlight glare: thermal finds him from about 50 m, the normal camera steadily only from about 18 m. Radar follows the oncoming car from 105 m.
- **Radar in rain:** 95 % of labelled cars up to 40 m (luck 30 %, dry 98 %), speed typically 0.6 km/h off.
- **Weak:** one chosen street, few labelled people, radar false alarms not counted, no day picture of this street.
- **Run rain2** (one detector for rain and dry) started.
- **Run rain2 finished:** the single detector finds 62 % in rain and 68 % on dry nights. Below our limit of 70 % dry, so it is **not** used. The pair stays (rain 60 %, dry 76 %, all 74 %).
- **Test repaired:** 38 "false alarms" were real people without a label. Taken out for every detector alike.
- **Hamilton people test:** no result, only one person is labelled correctly.
- **Rain and radar film is on GitHub.** Every scene checked: plates blurred, no face can be recognised, licence CC0.
- **Started: one joined system** (thermal, camera, radar, memory). Rules fixed before the first result: [daylayer/joined/RULES.md](daylayer/joined/RULES.md).
- **Joined system tested, passed:** thermal, normal camera, radar and memory together find 86 % of people (rain 80 %, dry 87 %), the best part alone 81 % (73 %, 82 %), same false alarms. Radar and memory help, the normal camera brought nothing extra. The gain could still partly be luck (range about 0 to 12 points).
- **Error found in our own test:** 35 of 377 people were not in the thermal picture and were counted as missed. Corrected, old pages marked.
- **Memory beside the car:** right place in 20 of 35 moments; false memories cut from 246 to 61 (the first version had 24 of 35).
- **Joined film made** from a rain drive and a dry drive (CC BY 4.0), on GitHub.
- **Direction set by Dileep:** everything we show is about night. Daytime material is used only in the background. The GitHub page and its drawings were changed to match.
- **Night exam passed:** 32 night drives never used before (15 snow, 9 rain, 8 dry), rules published first, one try. In snow the joined system finds 70 %, both thermal detectors 55 % (equal false alarms). With the limit fixed before: 66 against 48 %, 3 false alarms in 100 pictures. Weak: only 11 people, all snow from one night, fails with wet snow on both cameras (14 of 43).
- **Snow film made** and on GitHub, with a scene where it fails.
- **Dileep's idea: a camera shield.** Water-repellent window plus a small wiper, instead of accepting dirty cameras. The thermal camera needs its own window (germanium), because normal glass blocks heat. Design and sources: [docs/CAMERA_SHIELD.md](docs/CAMERA_SHIELD.md).
- **Dileep's handover tested:** wipers take turns, the open eye takes over. Virtual wiper on 16 night drives: 77 % of people known while a wiper moves, 79 % without wiper, 74 % if both are wiped together. False boxes the same (9.6 and 9.5 in 100 pictures). First count failed on false boxes, then repaired. Taking turns brings most; the handover helps mainly when the thermal camera is completely covered. [daylayer/wiper](daylayer/wiper/README.md). Film made.
- **Film "the whole system on one screen"** (Dileep's idea): driver's view in the middle, seven windows with real readings around it, rain, snow and dry night. Shown distance checked against the labels: typically 0.2 to 0.6 m off. A distance bug in the display was found and fixed by this check. [daylayer/cockpit](daylayer/cockpit/README.md)
- **Another car:** best match is "Seeing Through Fog" (Ulm, northern Europe) with thermal, radar and labelled people. Needs a registration by Dileep. [docs/NEXT_CAR.md](docs/NEXT_CAR.md)
- **Fast-car film** on the same screen, 25 to 70 km/h: stop line, every vehicle with distance and speed, first sight. Vehicle speed typically 0.4 to 2.1 km/h off, person distance 1.7 to 2.5 m, first second rough. Three errors found by checking and corrected (own speed in snow, people too tall in the heat picture, distance at speed).
- **Access to "Seeing Through Fog"** received by Dileep. Program written that fetches only the night pictures out of 580 GB: [daylayer/next_car](daylayer/next_car/README.md).

- **Test on another car** ("Seeing Through Fog", northern Europe, 4,437 night moments, 5,286 people). Nothing learned: joined 51%, thermal pair 40%, passed. Set up for this car: joined 70%, normal camera alone 75%, **failed**. Reason: people close together were melted into one find. Repaired on the learning part: **81% against 75%, passed**, in every weather. Control without the thermal camera: 81.0%, so here the thermal camera adds almost nothing. [All numbers](daylayer/next_car/RESULT.md)
- Found on the way: the two cameras of this car are not in step. Corrected from speed and steering, same allowance for every method, luck check added.

- **Taught the thermal detector the other car's camera: failed by our rules** (26 December). Thermal alone 42% instead of 45%, everything 80% instead of 81%. On kept-back pictures it finds the same people with half the false alarms, but many of the rest are real people counted as wrong, because the two cameras of that car are not in step. Not taken into the system, no more tuning on this dataset. [Details](daylayer/next_car/RESULT.md)

- **System 2, everything combined: did not take over** (26 December). 82.7% against 86.0% on the ten dark drives, one try. The old system stays. The finding part is now left alone, next is running it live. [Details](daylayer/system2/README.md)

- **It runs live on Dileep's laptop** (26 December). A recorded night drive arrives at 10 pictures a second, detectors, joining and memory keep up (about 57 ms per picture) and find the same people as in the test (61 of 75, test 59). From picture to screen 240 ms, mostly drawing; the drawing is now rebuilt. [Details](daylayer/live/README.md)

- **Calm eye cue in the live program** (26 December): calls only for the most urgent danger the driver has not looked at, silent once he has seen it. The mouse plays his eyes, the laptop has no camera. Time until he looks is saved, for a test with and without the cue. [Details](daylayer/live/README.md)

- **Live on the laptop, twice as fast** (26 December): picture to screen 117 ms instead of 240, 1,695 pictures, none skipped. First try of the eye cue: looked 0.8 s after the call (middle value, 10 calls, known drives, no comparison without the cue yet). New lock: red never starts later than the car needs to stop, whatever the driver sets. [Details](daylayer/live/README.md)

- **Real eyes instead of the mouse, prepared** (26 December): the live program can follow the driver's eyes with a normal webcam, after half a minute of looking at dots. The picture is never saved. Tested only with an imitated driver, first real try follows. [Details](daylayer/live/README.md)

- **Fair test of the eye cue, ready** (26 December): short pieces of night drives while the driver counts digits on a small display, each piece once with and once without the cue. Rules written before the first try. While building it, our system found a person whom the dataset had not labelled. [Rules](daylayer/live/RULES_EYE_TEST.md)

- **Real eyes work** (26 December): a normal webcam follows Dileep's eyes with a usual error of 46 of 1600 pixels. It felt a bit slow, so the sensors are now read at the same time and the screen moves on smoothly between two pictures. New speed on the laptop not measured yet. [Details](daylayer/live/README.md)

- **Circle around the danger** (26 December, Dileep's idea): his eyes only have to come inside a circle that fits the size of the person and the error of the webcam. It fills, then turns green. [Details](daylayer/live/README.md)

- **First run with the circle** (26 December): 18 runs with the webcam (usual error 100 of 1600 pixels), 2,240 pictures, 3 skipped, 114 ms from picture to screen. 22 dangers, looked at 20 of them, 0.6 s after the call (middle value of 14). With this error the circle is wide, so "looked" is counted generously. Known drives. The fair test is still to come.

- **Eye test, first round: does not count** (26 December): SPACE was never pressed, the explanation was not clear enough. Nothing measured, neither for nor against the cue. The key is now practised first. [Rules](daylayer/live/RULES_EYE_TEST.md)

- **Eye test, first round that counts: not decided** (26 December): with the cue he noticed people 0.06 s earlier on average, that is within chance. He knew the scenes and often saw the person before the cue called. Next: many new scenes, each shown once. [Result](daylayer/live/RULES_EYE_TEST.md)

- **Second eye test, ready** (26 December): 60 new night scenes from Korea (KAIST), each shown once: eyes only, clear view, clear view with the light. One digit to read instead of counting, because counting was too hard (Dileep). In some quiet scenes the light calls for nothing on purpose. Rules before the first try. [Rules](daylayer/live/RULES_EYE_TEST2.md)

- **Second eye test: strong hint, but not decided** (26 December): with the whole system he saw people after 0.93 s instead of 1.41 s and missed nobody. Chance 1.4 %. But he also pressed at 2 of 3 false calls, and our own rules do not allow that. Next: the light must show why it calls. [Result](daylayer/live/RULES_EYE_TEST2.md)

- **The light must be believed** (26 December, Dileep's decision): so it may almost never be wrong. Live system, 17 dark drives: 2 of 17 calls were for nothing, with a new rule 0 of 15 (same drives, needs new ones). Heat camera alone, 14 minutes: 3 of 390 calls clearly wrong, 11 not clear. New problem: it is right too often, also for people far to the side. [Details](daylayer/live/LIGHT.md)

- **Light only for people who can get in our way** (26 December): learned from 1,842 people in 8 hours of city driving (PIE, only numbers). First version failed our exam by one person and was not used. Second version passed on 182 Korean drives: 4 of 4 in time, 606 pictures with the light instead of 2,499. In the live system 86 instead of 244. Everybody else gets a quiet mark. [Details](daylayer/live/RULES_WAY.md), [film](Night_Confidence_Who_Gets_The_Light.mp4)

- **Calm screen** (26 December, Dileep): only the light on the road, no boxes, vehicles only on request (key V). The circle in which his eyes count still grows as the person comes closer, but nobody sees it. [Details](daylayer/live/README.md)

- **Calm version tried with real eyes** (26 December): 112 ms from picture to screen, 3 of 3 dangers looked at. Dileep's mark: 80, brightness is good. [Details](daylayer/live/README.md)

## 26 December 2026 (night): animals for the light, first try failed

**Goal (my idea):** animals are the main danger on dark country roads. They should get the same light, earlier than people.

**Found out:** our heat programs do not know animals. Of 208 deer sightings filmed from a moving car they found none.

**Tried:** an extra program only for animals, plus a close look that sorts out lane stripes and warm car parts. No false light on ten real
drives, but only 56 % of real Polish deer and boar at 10 to 30 m (needed: 90 %) and 2 of 208 deer from the moving car. Exam failed, so it stays out of the live program.

**Rule worth keeping:** deer near a road run without warning, in one study with a median of 4.6 s left. So the light may not wait for the animal to move.

**Next:** real heat pictures of animals at the road, and longer teaching on a graphics card. Details: [daylayer/animals](daylayer/animals/README.md)

## 27 December 2026 (night): animals, taught with real animals, much better but not enough

**Did:** taught the heat camera with real night videos of deer, sheep, dogs and others, and with 156 drives of roads without animals. Added a second, closer look and evidence over time.

**Exam, written before:** 51 of 60 animals beside the road get a light (85 %, needed 90 %). 2.2 false lights in 5 minutes (allowed: 1). Deer filmed from a moving car: 13 % (needed 50 %, first try 1 %). **Failed, so it stays out of the live program.**

**What I learned:** the light comes too late when we drive fast. Half of them come at 26 m or less, and above 60 km/h none of 7 came before our stopping distance. False lights come from paint on the road and from hot engines.

**Next:** finish the lesson that Colab cut off, teach far animals, and use the radar and the normal camera to tell what lies flat or belongs to a vehicle. Then a new exam with new material. Details: [daylayer/animals](daylayer/animals/README.md)

## 27 December 2026: stage 7 on film

**Made:** a 36-second film: ten seconds of the system at work, the same ten seconds with every sensor behind them, the numbers, and the light that guides the eyes. The project now counts its [stages](README.md#stages).

**Remade the same day with fast drives:** the first version showed a car at about 20 km/h, where anybody could stop. Now it opens at nearly 70 km/h on a dry dark road, then 58 km/h in heavy rain. A person walks beside the road. The light comes at about 60 m, and at that speed we need 42 m to stop. The normal camera never finds the person in this drive.

**Distances:** the film shows them recalculated afterwards from the car's own movement, checked against the labels (within about 2 m between 60 and 25 m). The live program guessed too near when the person was far away: 43 m shown when it was 61 m. That makes it warn early, but it must get better.

**Real or not:** the drive and all readings are real (DSERT-RoLL), calculated afterwards and smoothed between the recorded pictures. The clear view is shown brighter than in the live program. The person's shape inside the ring comes from the real heat picture and is also shown brighter. In the rain drive the sky is shown darker, because street lamps shine in the drops on the lens. The person walks beside the road, about 10 m to the side, and the recorded car did not react to our light: the film shows finding early, not a prevented accident. The eye movement is simulated.

## 27 December 2026: animals, the full lesson

**Done on Colab:** the whole third lesson (6,000 steps) and a new second look, 87 minutes.

**A fault found:** a few numbers in the network had grown too large for the small format we saved in, and became infinite. In the new file this switched off the part for large, near animals. Repaired by measuring them again (`animals/repair.py`); the repaired file gives the same values as Colab measured. Lessons are now saved in the large format. This morning's examined version had the same fault in a milder form; on the Illinois film the repair changes nothing for it.

**Practice test** (material already seen this morning, so not an exam):

| | This morning | Full lesson |
|---|---|---|
| Same 60 animals in the live program: light | 51 | 53 |
| Light with 1.5 s or more left | 46 | 51 |
| Typical distance of the first light | 26 m | 30 m |
| False lights in our ten drives (133 s) | 2 | 2 |
| Deer in the unknown film from a moving car (Illinois) | 27 of 208 | 15 of 208 |

**Learned:** more of the same lesson does not help. After 1,000 steps the values on kept-back places hardly moved, and on the unknown film it got worse. It needs new and different pictures, not more hours. Not in the live program. KAIST false lights were not measured again.

## 27 December 2026: animals, new material

**Why the unknown film went badly:** its deer are pale grey on grey, sharp, with warm legs and faces. Our lessons had mostly small, soft, bright animals. With stronger contrast alone, this morning's model finds 79 instead of 27 of 208 deer.

**New material:** 330 different 3D animals with free licences, turned into 5,598 heat-like pictures from every side, plus pale pictures and camera smear. Real heat films of deer from a car exist, but nobody has published them. Details: [ROUND4.md](daylayer/animals/ROUND4.md).

**Small trial on the processor** (12,800 pictures; the laptop run has 288,000):

| | Before | After the trial |
|---|---|---|
| Deer in the unknown film | 15 of 208 | 58 of 208 |
| Other finds in that film | 2 | 5 |
| Big animals, kept-back New Zealand places | 88 % | 80 % |
| Wrong finds on people, cars, empty, per picture | 0.47 | 0.42 |

So it learns the new without the full lesson, but loses a little of the old. Whether the full lesson keeps both must be shown. The film was used to find our weak points, so this is practice, not an exam.

**Next:** the full lesson on the laptop.

## 27 December 2026 (evening): two ideas tested, neither good enough, and where the real gap is
**Goal:** find what makes the system better next, with the recordings we already have, and find more suitable data.
**Done:**
- **Distance of far people.** Up to 45 m the shown distance is 2 to 5 % off (middle value). At 45 to 60 m it is 12 % off, beyond 60 m 21 %, mostly shown too near. I tried searching the radar echoes at the place where a person of that size should stand. On the ten drives the error fell to 8 % and 7 %, but only two drives got better, three got worse. On the 32 other night drives nothing changed: only two people there are 45 m or more away. My rule, written before that run, asked for a smaller error, so the change is **not live**.
- **Stronger contrast for pale people.** It helps with far animals, so I tried it for people in snow and rain (three ways, 15 drives, same number of wrong finds). No way was better overall: one gained a little on two drives and lost on others. **Not live.**
- **Where people are missed.** In light snow it depends on the drive: two of the six with enough people find 89 to 100 %, one 74 %, but three find only 17 to 22 %. In those three the person is 13 to 21 grey steps warmer than the surroundings, against 65 and 50 in the good ones, and mostly 40 to 65 m away.
**What I learned:** a trick on the picture is not enough for pale, far people. The detector has to be taught with such pictures, as with the animals.
**Data found:** LYNRED Mobility Dataset (France): over 250 recordings of people crossing at up to 250 m, and 8,000 heat and normal pictures from the road. I read its licence: research only. Teaching is allowed, but a detector taught on it may not be published or used to help drive a vehicle. So the main version stays free of it: it is used **as an exam** for our own detector, and no pictures go on GitHub. ZUT Poland part (33 GB): bad weather, real roads; so far I only used the Germany part.
**Next:** test the animal teaching that is running on the laptop, then teach people that are pale and far (from data that allows it), and measure the result on the LYNRED crossings.

## 27 December 2026 (night): the premium design, and the first exam on French roads
**The design everything is built for:** a unit at the inside mirror with two sides. Towards the road the heat camera and the normal camera,
towards the driver the usual mirror and an alignment sensor for his head. Only the windscreen shows the enhanced view. See
[the premium version](daylayer/premium/README.md). It comes later; first the basic version has to be strong.
**First exam on French roads (LYNRED, research licence, only numbers here):** the present heat camera detectors, unchanged, on 492 night
pictures of the set's own test part. At one wrong find in ten pictures they find 86 % of the people who are 70 or more picture points tall,
79 % at 40 to 70, 66 % at 25 to 40, 57 % at 15 to 25 and 20 % at 8 to 15. On 466 pictures of the other nights: 77, 71, 61, 48 and 19 %. These are
single pictures; radar, normal camera and memory are not in it.
**Tested, not good enough:** a second, zoomed look at the far part of the road. On 15 recorded drives it found no more people at the same
number of wrong finds. **Not live.**
**Next:** teach people that are small and pale, from data that allows it, and take this exam again.

## 27 December 2026 (late): the laptop run on animals, and the big run is built
**The laptop run (9,000 steps, second look 40 minutes):** the deer film from a moving car goes from 27 to **58 of 208**. On the 60 animals set into our drives it
gives 48 lights instead of 51 (45 instead of 46 with 1.5 s or more), with 1 false light instead of 2. Better on real deer, slightly worse on the big test: **not live**.
Averaging this version with the one from Colab gives only 29 of 208.
**The big run:** people that are small, far or pale, in a version for GitHub and a private one with the French pictures, then the animals once more. The rules
were written before it was started: [RULES.md](daylayer/big_run/RULES.md).

## 28 December 2026: the big run, checked. Nothing goes live
**Result:** [RESULT.md](daylayer/big_run/RESULT.md). The new version for GitHub finds more people in snow (49 % instead of 38 %) and is one point better on the French test pictures, but it is
worse at long range on the French country road (28 % instead of 80 % at 110 to 150 m). The rules were written before, so it stays out.
**A fault:** the private version with the French pictures broke in its first round, and my program did not notice. It does now: it stops when the error number becomes invalid.
**Good news from the exam:** the detector that is live already finds a crossing person at night in every picture up to 120 m on that road (one place, one person).
**Animals:** 60 of 208 in the film from a moving car (live version 27), but 46 of 60 set-in animals (live version 51). Two runs now lost several of the same kind: medium warm sheep and deer close to the road.
**Next:** find out whether these animals are lost by the detector or by the rules after it, and mend the French part before another long run.

## 28 December 2026: why the big run gave nothing for people, and the animals judged fairly

- **French part:** my mistake. The steps were too large, the numbers became invalid in the first round and my program did not stop. Mixing old and new detector (35 and 50 %) was worse than either, which shows how far they had moved apart.
- **Repair:** the gentle run (`daylayer/big_run/gentle.py`): smaller steps, a check after each round, a stop when it gets worse. Running on the laptop.
- **Animals:** with light settings of its own the new detector gets back the animals it had lost (51 of 60, as the live one). On 60 newly placed animals it is equal (55 against 56), with more false lights (3 against 2 in the drives, 7 against 3 in four parts of KAIST). Not live. See `daylayer/animals/RULES5.md`.

## 28 December 2026 (afternoon): the French pictures work, and real animals at last

- **Gentle run:** taught with smaller steps, the private version with the French pictures finds a person on a dark country road in every picture up to 200 m (old detector: 39 % at 160 to 200 m). It stays private: the licence is for research only.
- **Public version:** worse than the old one far away, so it does not replace it. Added as a third detector to the whole system it finds 86 instead of 70 % of the people in the snow exam at the same number of wrong finds. Not live yet: false lights and speed come first.
- **Animals, a hard truth:** on 632 real deer filmed from a car, and on 817 animals in nine films of others, the live version finds 30 %. The set-in test animals had been too easy. Three new sets with real animals were found, and the deer run is teaching with two of them and the deer from the car.

## 28 December 2026 (evening): animals get their first live version

- Paint run on Dileep's laptop: roads that fooled the detector were shown more often, with stripes and patches drawn on them. False animal lights in the ten drives 4 → 3.
- New rule: an animal must be warmer than what is around it. 3 → 2, and no real deer was lost.
- All exams: real deer 95 %, films 58 %, KAIST 3 false lights (limit 5), 108 of 120 set-in animals. One mark missed by one animal.
- So `START_LIVE` stays, and `START_LIVE_ANIMALS` is new, with a fifth drive (deer set in).
- Third detector for people: in snow 70 → 86 % of the people, on dry and rainy roads the same as before. Built in, but switched on only when it is needed.
- Still open: the light comes too late at high speed, and road paint fools it sometimes.

## 29 December 2026 (night): Dileep finds the road paint, and the program learns flat from standing

- Live test on the laptop: smooth, the animal part needs 7 ms. Dileep saw animal lights on road paint. Both were real mistakes: a worn crossing stripe and a lane dash.
- New rule: far away, the light needs the proof that something stands there. Less than 5 seconds away it always comes.
- False animal lights in the ten drives 2 → 0, animals found the same (108 of 120). The price: at 26 km/h and slower some lights come later, never with less than 2.7 s left.
- Leftover install files deleted on the laptop (351 MB), after checking that they were exact copies.

## 29 December 2026: more data

- Searched again for heat pictures. Animals from the ground hardly exist openly beyond what we use. Three good road sets were found, one of them from RWTH Aachen, with country roads, motorways, rain, fog and snow.
- `road_data/GET_DATA.bat` loads only the heat pictures. One part of each of two sets is kept as an exam from the start.

## 29 December 2026: more roads, and animals that are still far away
**Goal:** Light earlier on fast roads. Teach the detector with more data.
**Done:** Looked first at where the metres are lost. Animals that are easy to see get their light at 40 to 66 m. Late are the small ones: boar, dogs and sheep are only 5 to 8 points tall at 50 m. Two new road sets went through a check, 7,389 pictures. The present detector searched all of them, and Claude (the AI assistant) looked through all 728 pictures with a find. 13 of them show real dogs on a lead, so they must not be taught as empty road. The rules for the exam were written before the run (`RULES7.md`).
**What went wrong / what I learned:** RIFIR is not usable, its pictures are nearly black. Some of our set-in small animals were so faint or covered that nobody could see them, but they were taught as animals. Now each one has to stand out from what is around it. The present detector takes wheels, lamps, worn spots and leaves for animals on the new roads: a weak point that our old test roads did not show.
**Next:** The far run on the laptop, then the exams, one of them on 800 roads that no version has ever seen.

## 29 December 2026, evening: the far run did not pass
**Goal:** Find small animals at 40 to 75 m, at least 67 % in one picture.
**Done:** The run went through on Colab in 72 minutes. Tested on kept-back roads with 179 animals.
**Result:** Not passed. It finds 63 % instead of 58 %, but makes more than twice as many wrong finds. As strict as the present version it finds 53 %. The present version stays.
**What went wrong / what I learned:** More teaching does not help here, the limit is the picture. 28 % of these animals cannot be told from what is around them, they are 4 to 9 points tall. There was also a mistake in the start file (4 values too large for the small number format). It was mended and tested, and it did not decide the result. The teaching program now refuses such a file.
**Next:** No more runs of this kind. More distance needs a sharper heat picture, for example a second heat camera with a longer lens for the road far ahead.

## 29 December 2026, night: a sharper camera doubles the distance
**Goal:** The same as before: at 40 to 75 m find at least 67 % of the animals in one picture, with at most 2.5 wrong finds in 100.
**Done:** Tested the present detector on real night roads of "Seeing Through Fog", filmed with a heat camera 3.1 times as sharp as ours, next to the same pictures at the sharpness of our camera. Nothing was taught. Everything was fixed before the last exam.
**Result:** Our camera finds 45 %, the sharp one **71 %**. Found is reached. Wrong finds are 4.1 in 100 (ours 5.1), so that part is not reached yet. At 75 to 90 m the sharp camera finds about as many as ours at 40 m.
**What went wrong / what I learned:** A first try on daytime roads was useless, warm roads hide warm animals. The day of teaching brought nothing, the better picture brought a lot.
**Later the same evening:** 731 more roads that no step had used: 73.5 % found, 1.4 wrong finds in 100. All fresh pictures together (1,046 roads, 800 animals): **72 % found, 2.2 wrong in 100. The goal is reached**, but narrowly on the wrong finds, they were 4.1 in the first group. Most of them are on cars. A rule against cars was tried and not used, it also loses animals near cars.
**Next:** The same comparison for people far away, with the real people in these pictures.

## 29 December 2026, late: people far away, not passed
**Goal:** Show with real people that the sharper heat camera doubles the distance, as it did with animals.
**Done:** 4,437 night pictures of the Ulm set (clear, fog, snow), real people, measured distances. Rules written and published before the count.
**Result:** Not passed. At 60 to 100 m the sharp camera finds 3.6 times as many people as ours, but that is only 12.5 % instead of 3.5 %. The distance is not doubled.
**What went wrong / what I learned:** The camera is not the weak part here, the people detectors are. They were never taught small people far away. The animal detector was.
**Next:** Teach the people detector people far away, on other pictures. The Ulm nights stay the exam.

## 29 December 2026 (late evening): far people, research before the next run

- No training. First read what worked elsewhere, then tested each idea on pictures we already have: [RESEARCH.md](daylayer/far_people/RESEARCH.md).
- **Does not work:** enlarging the horizon, adding up several pictures, far people from one foreign camera. **Not enough:** joining our two detectors better (+2.6 points, but worse close by).
- **Works:** teaching with pictures of the camera itself: +3.5 points at 60 to 100 m (0.5 to 6.7), +7 to +11 closer. So the mark of 3 points is possible, narrowly, with the sharp camera.

- **People run built** ([rules](daylayer/people_run/RULES.md)): four teaching parts on the laptop, waits for the other run by itself. While testing it: the detector of 25 December together with the rain detector finds 31 instead of 25 of 100 people at 60 to 100 m, without any new teaching. That is the new bar.

## 30 December 2026: the people run

- [Result](daylayer/people_run/RESULT.md): one newly taught detector finds 30 instead of 25 of 100 people at 60 to 100 m and 65 instead of 53 at 30 to 50 m. **But it does not beat the bar of 31** set the evening before: mark 1 reached, mark 2 not.
- All ways stop at 30 to 32. The heat picture alone seems to be at its limit with this kind of teaching. Many of the people it misses are found by the normal camera, so the next step is both cameras together.

- **Why nothing passed** ([theory](daylayer/people_run/THEORY.md)): the exam was the wrong one (known since 26 December, used again by mistake), and a person must be about 20 points tall in the heat picture. Our present camera gives that only up to 35 to 43 m, enough for about 50 km/h. The sharp one gives it up to 108 to 132 m, enough for 100 km/h. The lens is the limit, not the teaching.
- Goal, written down: 9 of 10 people noticed early enough to stop at 100 km/h.

- **Stop-in-time exam** ([result](daylayer/stop_in_time/RESULT.md)), strict alarm limit, no teaching: at 80 km/h 97 of 100 drives in time with the sharp camera (present camera 9). At 100 km/h 58 (present camera 0). **The goal of 90 is not reached yet.** With a loose limit it would be 95: the people are seen, but false finds stand in the way.

- **What it takes for a person** ([measured](daylayer/stop_in_time/MISTAKES.md)): eleven measures of a human in the heat picture, with limits. On each one 81 to 96 % of the mistakes lie inside the human limits, 44 % on all at once. Sorting by limits does not work. They are not forgotten people: the normal camera confirms 96 % of the people and 5 % of the mistakes. So a second sensor has to decide.

- **The concept is now one line** ([page](daylayer/CONCEPT_LIGHT_CHECK.md)): heat leads, radar adds distance and movement, and in doubt the headlight points there and the normal camera checks. Theory: enough light and time at 100 km/h, dark clothes are the hard case. Not tested yet.

- **Laser and all sensors weighed together** ([same page](daylayer/CONCEPT_LIGHT_CHECK.md)), theory: to reach 90 of 100, one helper beside the heat camera must be right 89 % of the time, two 81 %, three only 76 % (if their errors are independent). Next: test it on the Korean drives.

- **Licence corrected** (30 December): the Korean drives (DSERT-RoLL) are CC BY-NC 4.0, research only, not CC BY 4.0 as this repository and the film credits said. Pages corrected; the finished films still carry the old line.

- **Heat leads, radar, laser and normal camera help: counted** ([result](daylayer/sensor_team/RESULT.md)), 42 night drives, 27 people, up to 60 m. All four 71 of 100 at 1 false in 100 (heat alone 64), 82 at 1 in 10 (76). Goal of 90 missed; the laser alone is right 80 % of the time on doubtful finds but gave nothing at the strict limit, because the edge of one car fools heat, radar and laser together. In snow 30 % of the people are never proposed by the heat detectors.

- **People, animals and look-alikes measured in numbers** ([page](daylayer/sensor_team/FINGERPRINTS.md)). A car's edge and a post are as tall as a person, but each look-alike has one number that gives it away. Teaching these numbers to the joining part brought nothing (69 against 71). The "never found" people showed a mistake in my counting: pairs were counted as half missed. Light at the person: 75 strict, 87 loose, without snow 84 and 94. Snow is the biggest gap; theory: up to 84 and 95 if the finder learns faint bodies.

- **All-in-one run ready for Colab** ([rules](daylayer/all_in_one/RULES.md)): people, faint snow people, pairs, animals and look-alikes in one heat detector. The rehearsal caught a mistake: many teaching people were daytime people colder than the street. They are left out now.

- **All-in-one run done** ([result](daylayer/all_in_one/RESULT.md)): one heat detector for people and animals. Alone it is better than both older ones (snow 75 against 69 and 64, other nights 82 against 66 and 77) and finds 93 % of the deer. The joined system gains little: 77 of 100, before 75. Marks for snow and all nights missed. 26 of 27 people get a light, before 24. In snow only shoes and legs still glow.

## 30 December 2026, evening: stacking is dead, the laser may find too
- Stacking heat pictures against snow noise: measured before building, brings nothing. The grain repeats from picture to picture (64 to 74 % the same in snow). Not built.
- Instead a warm thing of human size in the laser may become a find too. Light at the person, strict: 75 to 79 of 100, snow 61 to 69. Loose: 87 to 92, snow 76 to 88.
- Two marks missed by less than a point (snow 70, all 80), two reached. The gain over all nights is above chance (1.3 to 8.1 points).
- Warning: the people were labelled with the laser's help, so this flatters the laser. [Result](daylayer/sensor_team/RESULT_LASER_FINDS.md)

## 30 December 2026, night: what the light spot can and cannot do
- The normal camera zooms into the doubtful place instead of looking at the whole picture. In medium light it keeps 79 % of the people and is fooled by 1 % of the false finds.
- But of the people the other sensors doubt it confirms only 19 %. Looking at 43 of the others: 20 have glare or dirt on the lens, 8 are dark, 6 hidden behind a car, 4 at the edge, 5 visible.
- So light alone will not reach 90 here. The whole system goes from 79 to 81 with the zoomed look, which can still be chance. [Result](daylayer/sensor_team/RESULT_LIGHT_SPOT.md)

## 30 December 2026, night: teaching the zoomed camera, small test, not passed
- The camera look was taught with US night pictures (glare and drops added) and the other Korean nights. It confirms 27 % of the people in doubt (mark 40), the system goes from 79.3 to 82.8 (mark 84). No big run.
- Learned: pictures from the own camera help much more than foreign ones.
- New lead: 51 of the 117 lost moments come within 2 seconds after the same person was already sure. Hold on to people once found. [Result](daylayer/sensor_team/RESULT_NIGHT_EYE.md)

## 30 December 2026, night: hold on to people once found
- Keeping the light on for 1 s even when no sensor sees anything any more: fails (79 to 50 at the strict limit), ten times as many false finds.
- Keeping it only while a weak find is still there: 79.3 to 83.7. A candidate, not proven: not the version chosen before the count, and the range of the gain just includes 0. [Result](daylayer/sensor_team/RESULT_HOLD.md)

## 30 December 2026, late: exam for holding on, people part passed
- On five night drives of another car and heat camera (KAIST), never used for this before: 78.4 to 83.3 of 100 at the strict limit, range of the gain 2.2 to 7.1.
- 184 of the 249 strongest "false" finds there are real people without a label.
- False finds part passed too: 23 never judged Korean night drives with all sensors, 0 false finds in 1,008 pictures at the strict limit. The only labelled person there is missed, though.
- Holding on for 1 second belongs to the system now: 83.7 of 100 at the strict limit on the 42 old drives. [Result](daylayer/sensor_team/RESULT_HOLD_EXAM.md)

## 31 December 2026: the night run, missed alone, strong together
- 5,363 Ulm night pictures with snow and fog taught the sharp camera's detector on the laptop. Alone it stops in time at 100 km/h in 48 and 57 of 100 drives, the old one in 59. Marks missed.
- But old and new make different mistakes. Averaged, nothing learned: 80 of 100 at the strict limit, 100 at 80 km/h. Seen afterwards, so it needs a fresh exam.
- The detector twice as large finished at noon: 71 alone (one try), 84 together with the others. The mix of four is fixed, the exam on 8 unused night rides is prepared (an exam at sunset was dropped: the heat camera is for the night). [Result](daylayer/night_run/RESULT.md)

## 31 December 2026, noon: the mix passes its exam at night
- Dileep: the heat camera is for the night, not for sunset or day. The sunset exam was dropped before counting.
- Instead: 8 unused night rides of a cyclist. At 100 km/h the mix of four stops in time in 93 of 100 drives, the old detector in 87. Goal of 90 reached for the cyclist.
- For people on foot the mix stands at 84. Weak: woman in winter, man with a dog, one country ride (52), and 120 km/h. [Result](daylayer/night_run/RESULT_NIGHT_RIDES.md)
- Film of three of the rides, old against the four, made on the laptop (`night_run/film/film.py`). First light at 129 against 122 m, 121 against 107 m, in town both at once. Private: the licence of the pictures does not allow sharing.

## 31 December 2026: Are our false finds real people? The blind check failed by one
**Done:** Dileep looked at 30 strong false finds (28 look like people), then at 100 places in mixed order with hidden checks.
**Result:** 10 of 12 known people recognised (needed 10), 3 of 12 empty spots called a person (allowed 2). Not passed, so our numbers stay: 84 for the mix of four on foot. He called 55 of 76 finds a person, so many labels are probably missing, but this sheet cannot prove it.
**Decision:** no softening of the rule afterwards. A better sheet with larger pictures after the far-people run. See daylayer/night_run/RESULT_EYES.md.

## 31 December 2026: The far-people run froze
**What went wrong:** the teaching stopped moving at 13:42 in round 1 of 10, with no error. The reason is not known yet.
**Done:** the run now notices when a part says nothing for 10 minutes (teaching) or 15 (looking), writes down what the computer was doing, closes the frozen part and goes on from the last saved round. Rehearsed with a part that freezes on purpose. Teaching, exam and marks are unchanged.

## 31 December 2026: A larger input picture helps a lot, first look
**Seen:** the same detectors with 1,280 instead of 960 points: the mix of old, all2 and med1 is in time in 94 of 100 drives (people on foot, 100 km/h, strict) instead of 83 to 84. Same six known recordings and put together afterwards, so no result yet. Rules for the exam on the 8 night rides: daylayer/far_people_run/RULES_BIG_INPUT.md.
**The freezing:** a second freeze at 14:22, noticed and started again by itself. The card was almost full (3.84 GB in use) and the driver had reported a lack of memory before; that is the likely reason.

## 1 January 2027: The far-people run did not pass
**Result:** with the two newly taught detectors the mix is in time in 83 of 100 drives on foot (before 84) and in 85 on the night rides (before 93). All marks failed; the mix of four stays.
**What I learned:** many shrunken, faint people in the lesson made the detectors jumpy with small things and worse with a cyclist close by. Bigger pictures look like the better way than more teaching: 94 on foot with the old detectors, to be tested on the night rides next.
**Next:** the larger-input exam on the 8 night rides.

## 1 January 2027: The bigger picture on the night rides, and a better eye test
**Result:** three detectors with the larger input: 94.1 on the 8 night rides (mix of four 92.9), no ride worse, but the weakest ride stayed at 54 (needed 61.5). Two of three marks, so by our own rule it is not the main version yet.
**Next:** third eye test, one large place after the other, with the picture before and after. Rules: daylayer/night_run/RULES_EYES_3.md.

## 1 January 2027: Our "mistakes" were mostly real people
**Result:** Dileep passed the third eye test without one miss in the hidden checks (15 of 15 people, 0 of 20 empty spots). 77 of the 99 strongest false finds are people or cyclists nobody had labelled.
**Numbers, 100 km/h, strict, three detectors with the larger input:** 94 on foot and 94 on the night rides with the labels as they came; 100 and 100 after the eye test. 120 km/h: 24 and 6, after it 49 and 48. Both numbers are always given together.
**Decision:** the three detectors with the larger input are the version we go on with: in both exams and both ways of counting at least as good as the mix of four, with one detector less. (The mark for the weakest ride had failed by the old labels; that stays written down.)
**Next:** 120 km/h, a second judge, and false finds over the whole chain of sensors.

## 1 January 2027: A second judge confirms it
**Result:** a friend who does not work on the project repeated the eye test, with a new order and new hidden checks: 14 of 15 known people, 0 of 20 empty spots. Both call 64 of the 99 strongest false finds a person. Counted only with those: 100 on foot and 100 on the night rides at 100 km/h (94 and 94 with the labels as they came), 49 and 44 at 120 km/h.
**Next:** the false alarms that are left (antennas, traffic lights).

## 1 January 2027: Few false alarms are left
**Seen:** in about 94 minutes of night driving (1,889 pictures, one every three seconds) 2,767 finds are people and 11 to 20 are not. The limit was set on the same pictures, so this is a look and no exam.
**Dropped:** the rule that every head lies near one line in the picture. It would lose 1.4 to 3 % of real people and remove about one mistake.
**Next:** the night videos of the stereo part of LYNRED, to test the light with two looks in a row. See daylayer/night_run/FALSE_ALARMS.md.

## 1 January 2027: Built: the night films from a moving car
**What it is:** three minutes of night driving as film, two heat cameras. First time we can count how often the light would come on for nothing, and check the real height of a find with the second camera. Rules and marks first: daylayer/film_run/RULES.md.
**Found before the start:** two of the three films come from the same drives as some pictures our limit was set on. Written into the rules.

## 1 January 2027: The night films from a moving car
**Result:** in three minutes of night driving in town the light comes on 124 times for a person and almost never for nothing: 0.07 a minute, or 1.2 a minute if everything unclear counts as a mistake. Once on a person, it is on in 98 % of the looks. Two judges, both passed.
**Failed:** the size check with two cameras. It loses 10 in 100 real people, so it stays out. The distance itself works.
**Next:** who gets light in a busy street; how many people are missed on a moving drive; the page for an expert reader.

## 1 January 2027: Decision by Dileep: the light is for dark roads
**Decision:** no light spots in lit streets. There is enough light there, and putting light on so many people would disturb them. On a dark road the light is right, because it helps both sides: the people in the car and the person or animal walking in the dark.
**What follows:** the light needs to know whether the road is dark. The night films were lit town streets, so they show how seldom the light is wrong, and not the place where it will be used. The same count is still missing for a dark country road.

## 2 January 2027: Built: our heat camera against a normal camera on the same pictures
**What it is:** the strongest public detectors look at the normal pictures of the same 1,889 moments of night. The best of them is compared with ours at equally many false finds. Rules and marks first: daylayer/camera_run/RULES.md.

## 2 January 2027: In lit streets a normal camera is just as good
**Result:** on the same 1,889 night pictures our heat camera finds 33 of 100 people and the best normal camera 34, at 1 false find in 100 pictures. All marks failed.
**What I learned:** of 4,918 people only 18 stand in a dim place and none in the dark. Where it gets darker (700 people) ours finds 32 and the normal camera 17. This was looked at afterwards, without marks. It is the reason for the decision to be there for dark roads only.
**Next:** a comparison on a dark road.

## 2 January 2027: how wide should the heat camera look?
Richard Minsoo Go answered: first interfaces, then cost and position of every part, then which car version gets what. So we now go through the system part by part.

- **Place:** at the mirror behind a special window, with heater, water-repellent layer and the car's wiper. Not built, not tested.
- **Angle:** first guess 24 degrees, it was wrong. Tested on our 925 real crash sites: with 640 points **30 degrees** is best (78 of 100 in time, 24 degrees 75, 42 degrees 60). A camera with 1,280 points at 42 degrees reaches 86 of the 87 that the roads allow.
- **Mistake on the way:** I had the angle of our exam camera wrong (it is 30 degrees), and random comparison spots were first counted as crash sites. Both corrected before the result.
- **Gap:** fast animals from the side. [Result](daylayer/camera_angle/README.md)

## Next steps

**Now**
- [x] Public demo on PandaSet: day view, night comfort, improved memory and gaze cue on one San Francisco street
- [ ] Put the improved memory into the viewer
- [x] Test the memory with the detector on many unseen drives (passed)
- [ ] Test it with more people in the dark and more cyclists
- [ ] Use the final memory in the film and the viewer
- [x] Dark road with a thermal camera (day view version 9)
- [x] Teach the thermal detector rain (run rain1)
- [ ] Count again on night drives not used so far, more rain above all
- [x] One detector for rain and dry: tried (rain2), missed the limit, the pair stays
- [x] Exam on the Hamilton night rain: no result, too few correct labels
- [x] Radar in the rain (version 11)
- [x] Join radar, thermal, normal camera and memory (daylayer/joined)
- [ ] Memory: fewer false memories, better distance for people who walk
- [x] Exam of the joined system on night drives never used before (passed)
- [ ] Night exam with another car and another city (Seeing Through Fog, waiting for access)
- [ ] Test the steadier memory of the one-screen film on all drives, with the corrected distances
- [x] Camera shield: virtual wiper with handover tested
- [ ] Handover only when the thermal camera is wiped, then count on new drives
- [x] Busier dark road and a sharper picture (day view version 10)
- [ ] Ask the STheReO authors whether pictures may be shown publicly
- [ ] Real-time speed
- [ ] Real eye tracker, then a study with drivers

**Earlier list**
- [x] Run the night training in Colab and compare before/after on the same 2,000 images
- [x] Train on day + night images together and check day performance
- [x] Runway-style road-edge lights in the prototype, near range (road-area model + edge fitting)
- [ ] Runway lights far ahead and on curves (needs map + GPS data): paused
- [x] Test on thermal driving images (Teledyne FLIR ADAS dataset)
- [x] Train the detector on thermal images and re-test
- [x] Detection by distance vs stopping distance (up to 60 m)
- [x] Warning distance for 100–120 km/h, and pixels needed (shrunk thermal frames)
- [ ] Real long-range thermal footage (150–250 m)
- [ ] Dad's feedback on the progress and experience videos (sent 12 Dec)
- [x] Real roads: line of sight on NRW laser height models (realroads3)
- [x] Run 5: line-of-sight ceiling + speed sweep with error bars (GitHub-only Colab run)
- [x] Run 6: 50 drives, ray-cast line of sight, lens direction check
- [x] Read the full JRC paper (Donà et al. 2025) and Gouda et al. 2021, and position against them
- [x] Run crashes1: line of sight at real night pedestrian crash sites
- [x] Second, independent line-of-sight check on a sample of real-road cases (as Gouda did): 0.4% difference
- [x] Narrow the trees-over-road uncertainty: point cloud says the view under road canopy is mostly open (C ruled out)
- [ ] Street View check of 20 sites
- [ ] Limitation: obstacles under trees missing from airborne data; spot check with Street View
- [x] Combine thermal + normal camera; calm alert threshold (about 0.6)
- [x] Confirm objects over several frames: steady warning rule (3 of 5 frames), simulated approach at 120 km/h
- [x] Same rule on real thermal driving video (ZUT, Berlin nights): 68% warned, 8.6 false warnings per 10 min
- [ ] Cut false warnings in the city (posts, poles) without losing people
- [ ] Test on hot-night data
- [x] Results for the darkest scenes only (camera models, BDD100K)
- [x] Thermal vs camera on darker roads and a new thermal camera (KAIST)
- [x] Train thermal on several cameras (FLIR + ZUT): unseen KAIST camera 43% → 80% in the darkest scenes
- [x] Pitch deck updated with measured results
- [x] Animal detector: deer, fox, hare, dog, cat (wild boar not yet testable)
- [ ] More wild boar / roe deer data, ideally thermal from roads
- [ ] "Approaching" warning for animals on video

<!--
Template for new entries:

## DD Month YYYY: title
**Goal:**
**Done:**
**What went wrong / what I learned:**
**Decision:**
**Next:**
-->

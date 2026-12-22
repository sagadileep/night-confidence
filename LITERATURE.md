# Related work and what Night Confidence can claim (checked 2026-12-19)

Quick, targeted check per claim (web search + abstracts). The two closest papers (Gouda et al. 2021, Donà et al. 2025)
were then read in full on 19 Dec (section 4). Not a full survey: repeat properly before submitting a paper.

## 1. Sight distance from laser height models: an established method, NOT ours
- Road engineers have measured *available sight distance* from LiDAR since the late 2000s: DSM/DTM + observer and target
  points along the lanes + line-of-sight test (e.g. Castro et al. 2011/2014 with airborne LiDAR and GIS; Gargoum,
  El-Basyouny & Sabbagh 2018, J. Comput. Civ. Eng.; SiDAL, Oregon DOT report; Agina et al. 2021, TRR, passing sight
  distance on rural highways; network-level studies, e.g. 402 curves on 12 rural highways).
- Our line-of-sight method (DGM1/DOM1, eye 1.1 m, target 1.0–1.6 m) is the same family. We must cite this and not claim the method.

## 2. Automated-vehicle sensors on curves and crests: studied, close to our sensor finding
- Khoury et al. 2019 (J. Adv. Transportation): AV sensors' line of sight can still be blocked on horizontal curves.
- Gouda, Chowdhury, Weiß, Epp & El-Basyouny 2021 (Automation in Construction 129, 103820; read in full, section 4): ray casting in voxelised LiDAR point clouds with a
  sensor view frustum; sight distance vs stopping distance; "automated speed" limits per curve/crest; some AV scenarios unsafe.
- Industry knows the FOV–range trade-off (FLIR: 50° lens ~67 m, 18° lens ~186 m pedestrian detection).
- => "A narrow long-range lens misses people on bends" is NOT new as a principle. What we add: it measured for pedestrians at
  night with thermal detection curves from real data, and the share of the line-of-sight limit each lens setup reaches.

## 3. Thermal cameras for night pedestrians: studied
- Lynred (Jobert et al. 2024, arXiv 2410.04928): thermal AEB camera requirements for the 60 km/h NHTSA case; QVGA 90 m, VGA 140 m.
- JRC + Lynred (Donà et al. 2025, TRR 2679(3); read in full, section 4): thermal detection up to 150 m (~13-15 px), simulated safety benefit on rural roads,
  high-resolution thermal clearly better mainly at higher speeds.
- Our thermal model (real FLIR night data) is more pessimistic than both; checked with a 1.4x / 2x detector sensitivity.

## 4. The two closest papers, read in full (19 Dec 2026)

### Gouda et al. 2021, "Automated assessment of infrastructure preparedness for autonomous vehicles"
- **Data:** mobile laser scanning (car-mounted RIEGL VMX 450, 150-1000 points/m2) from Alberta Transportation, 2013-15.
  Only **18 km of two rural highways** (Hwy 11: 10 km, Hwy 32: 8 km).
- **Method:** voxels of 0.1 m, ray cast (Bresenham) from an observer at 1.2 m to a target at **0.38 m** (an object on the
  lane, not a person), checked against a 5-sensor set modelled on a commercial car (ranges 250/150/80/80/60 m, horizontal
  fields of view about +-17.5 to +-112.5 deg). Available sight distance -> "safe speed" with the AASHTO stopping formula
  (3.4 m/s2, AV reaction 0.5 s). Checked against a second, independent algorithm: agree within 1.8-1.94%.
- **Results:** sight distance along the road and 12 obstruction spots, mostly crests (pavement blocks the view); thresholds
  at 110 km/h: 215 m (human, 2.5 s), 169 m (AV, 1.0 s), 154 m (AV, 0.5 s).
- **Not in it:** pedestrians at the roadside, night, thermal or any detection model, a share of people warnable in time,
  any comparison between regions or terrain. They name "network level" and "cameras have limited range at night" as future work.
- **Their criticism that applies to us:** airborne laser data (our DGM1/DOM1) sees only from above, so obstructions under
  trees can be missing. Our road corridor rule (surface = ground within +-5 m) shares this weakness: guardrails, signs, hedges
  under canopy are not modelled. Must be stated as a limitation; a spot check against Street View or mobile LiDAR would help.
- **What we should copy:** an independent second line-of-sight method on the same cases (they report % agreement). Our
  analytic crest/curve tests are a start, not the same thing.

### Donà et al. 2025 (online 2024), "Thermal Cameras and Their Safety Implications for Pedestrian Protection" (JRC + Lynred)
- **Experiment:** JRC test site Ispra, March 2023, 207 scenarios, 4 people, day/sunset/night. **Both cars stood still**; the
  pedestrian crossed the lane at set distances. Flat site with open sight (trees and buildings at the side only).
- **Sensors:** Lynred QVGA 320x240, 6.2 mm lens, 36 deg HFOV; VGA 640x480, 14 mm lens, 31 deg HFOV; ResNet50 retrained on
  <5,000 thermal images, 60% threshold. Visible baseline = a commercial car's trifocal camera, judged only from the dashboard icon.
- **Results:** VGA >80% median confidence up to 120 m, detections to 150 m; QVGA good to ~80 m. No effect of light level
  (t-test p > 0.5). Simulated (fuzzy safety model, Euro NCAP-style crossing, 2-37 m/s, start 10-130 m, 10,800 runs): VGA thermal
  adds no crashes over perfect detection; visible camera at night fails even at urban speeds.
- **Pixel check (their own lens formula, 1.70 m person):** VGA at 120 m = 16 px, at 150 m = 13 px; QVGA at 80 m = 11 px.
  So >80% confidence at ~16 px, not ~19 px as written in our earlier note. => A JRC-class detector is closer to our 2x
  sensitivity case than to 1.4x. Note: their curve is median *confidence*, not detection probability.
- **Not in it:** line of sight, curves, crests, real road geometry, pedestrians standing at the roadside, any network or regional
  view. They state the lens field-of-view vs range trade-off (wider lens sees people to the side but smaller) only as a topic
  "for future research".
- **What it means for us:** even their best setup (VGA, 31 deg, ~150 m) is short of the 191 m needed at 100 km/h on a straight
  road. And our ceiling shows that on hilly roads even a perfect sensor reaches only ~36% of people in time: the road, not the
  detector, is the limit there. That is the gap our work fills.

### Verdict after reading both
Neither paper covers our main result (share of roadside pedestrians warnable vs speed, terrain-driven regional difference) or
the field-of-view trade-off measured on real roads. The novelty claims below hold. Both papers must be cited, and Gouda's
airborne-data criticism answered in the limitations.

## What we did NOT find anywhere (claim as "to our knowledge", re-check before publishing)
1. The question as a share of **roadside pedestrians that any forward sensor could warn in time**, as a function of speed,
   on real rural roads at night.
2. A **regional comparison driven by measured terrain**: 17 rural regions of a whole German state from free statewide 1 m
   airborne laser data (DGM1/DOM1) + OpenStreetMap: flatter half 78% vs hillier half 36% at 100 km/h, rank correlation -0.82.
3. The **combination**: same pedestrian cases evaluated for line of sight, eye baseline (simulator), visible camera
   (simulator) and thermal lens setups, fully open and reproducible from free data.

## Honest positioning
An application and integration contribution, not a new method. Strongest angle: an open, state-wide, terrain-resolved estimate
of how much of the night pedestrian risk on rural roads is warnable at all, and what that means for sensors and speed limits.
Must cite and compare with: Castro, Gargoum/El-Basyouny/Gouda (sight distance, AV preparedness), Khoury, Lynred, JRC.


## 5. Wide search, 22 December 2026 (English and German)
**No study found** that measures sight distance at night pedestrian crash sites across a whole region. Absence of a hit is not proof.
**Closest or challenging work:**
- **Hall 1981** (New Mexico, 95 sites, via FHWA-SA-04-008): 85% of sites had >= 1,000 ft daytime sight distance to a 4 ft pedestrian.
  Our figure is 44% >= 305 m. Must be cited and explained (landscape, vegetation, target height, method unknown). Get the original.
- **Combs et al. 2019**: ideal sensors, US deaths; 63 dart-outs unavoidable, 3,386 preventable; stopping distance not modelled;
  curves, hills, vegetation not mentioned. Our work fills exactly this hole.
- **Megat-Johari et al. 2023** (Utah, 274 miles): crashes rise as sight distance falls; no pedestrian or night analysis.
- **Graubohm et al. 2023**: speed limit from occlusion, urban parked cars, simulation only.
- **Liu, Gargoum, Sayed 2026** (AAP 229, 108444; read in full): 30 km of one mountain road in British Columbia, 308 curves, posted
  50-70 km/h, car-mounted laser, target 0.6 m (standard object). Human, partly and fully automated cars compared by the probability that
  sight distance is too short. Automation lowers risk only if the car brakes hard: 95th percentile of that probability 1.0 with
  comfortable braking (2.3 m/s2), 0.52 at 3.4, 0.24 at 4.0. NO pedestrians, night, crash sites or crash data. Same journal as our target:
  their "who brakes and how hard" idea must be credited; our step is real night pedestrian crash sites, a whole state, 100 km/h roads.
- **Utriainen 2020** (read in full): all 40 fatal car-pedestrian crashes in Finland 2014-2016, investigated in depth; 28% (limited
  automation) to 73% (full) avoidable; 11 in the dark. Sight distance used only in 4 cases, taken from crash files, no road model. Brakes
  at 6 m/s2 only when the person steps onto the road, which we adopt as second case.
**Found by this search: a flaw in our own headline.** "Beyond any forward sensor" used a human driver's reaction and comfortable
braking. With automatic braking the road is the limit at only about 6% of sites at 100 km/h (published reaction and braking values). Claim, title and draft changed.

## 6. Is a "safe night speed map" new? (22 December 2026) No.
- **V-ISA** (Hazoor, Lioi, Bassani 2021, TRR, doi:10.1177/03611981211008885; Hazoor et al. 2022, AAP; Politecnico di Torino): in-car system
  that sets a real-time safe speed from available sight distance and stopping distance. Tested with drivers in a driving simulator, on curves
  with limited sight. Abstracts and excerpts only, NOT read in full: priority.
- Safe speed from map curvature: common in patents and products (TomTom ADAS map). Patent application US 2021/0197818: speed limit from the
  range of vision seen by a camera. DE102020003073B3: map data used to detect a crest the car cannot see over.
- Gouda et al. 2021: maximum safe speed for automated cars from sight distance on 18 km of road.
**Decision:** do not present the map or the sight-safe speed as our invention. Not found so far: a test of such a speed rule at real night
pedestrian crash sites, with its cost in travel time. That would be a test of an existing idea, credited to its authors.

## 7. Day view at night (22 December 2026)
- **Honda, JP7966376B2** (filed 21 March 2025, published 15 December 2026; read through a patent database page, not the full original): projects scenery
  recorded at another time; claim 3 is a daytime recording shown at night. The page does not mention moving objects or precise alignment.
- **Daydriex** (Applied Sciences 2021, 11(5), 2013): GAN night-to-day translation with street view hints; 30 people rated how natural it looked,
  not whether they saw hazards. Says old cars can faintly appear; how well real objects are kept was not measured.
- **Not found in two searches:** a measurement of how often real road users vanish from such a view, or a hazard-detection test with drivers.

## 8. Data to check the memory (22 December 2026)
- **Oxford RobotCar, full version:** same night drive with side and rear 180 degree cameras. WITHDRAWN by Oxford on 22 October 2026, reason not stated: do not use further without asking them.
- **PandaSet:** six cameras, day and night, labelled objects, licence that allows commercial use. Now first choice.
- **Ithaca365:** same 15 km route 40 times, day and night, but front cameras only according to the MARS paper.
- **US8164543B2:** full-windscreen head-up display that lays a thermal image over a pedestrian the driver cannot see. Prior art for showing hidden people.

## 9. Eye tracking for warnings (22 December 2026, search results and abstracts, not read in full)
- **Dorr, Pomarjanschi, Barth, Martinetz (Luebeck):** warnings only when the driver has not looked at the pedestrian; driving simulator, 11 vs 9 people in the first paper;
  fewer accidents, eyes on the pedestrian sooner (0.375 s vs 0.487 s mean in the later paper).
- **US10336323B2, US9505413, DE102022213147A1:** warnings lowered, repeated or brought forward depending on gaze. Freedom to use not checked.
- **Looked but failed to see:** Herslund and Joergensen 2003 and later work: a look does not prove awareness.

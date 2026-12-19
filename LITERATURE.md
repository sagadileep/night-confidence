# Related work and what Night Confidence can claim (checked 2026-12-19)

Quick, targeted check per claim (web search + abstracts; several full texts are paywalled). Not a full survey: repeat
properly before submitting a paper.

## 1. Sight distance from laser height models: an established method, NOT ours
- Road engineers have measured *available sight distance* from LiDAR since the late 2000s: DSM/DTM + observer and target
  points along the lanes + line-of-sight test (e.g. Castro et al. 2011/2014 with airborne LiDAR and GIS; Gargoum,
  El-Basyouny & Sabbagh 2018, J. Comput. Civ. Eng.; SiDAL, Oregon DOT report; Agina et al. 2021, TRR, passing sight
  distance on rural highways; network-level studies, e.g. 402 curves on 12 rural highways).
- Our line-of-sight method (DGM1/DOM1, eye 1.1 m, target 1.0–1.6 m) is the same family. We must cite this and not claim the method.

## 2. Automated-vehicle sensors on curves and crests: studied, close to our sensor finding
- Khoury et al. 2019 (J. Adv. Transportation): AV sensors' line of sight can still be blocked on horizontal curves.
- Gouda, El-Basyouny et al. 2021 (Automation in Construction / CACIE): ray casting in voxelised LiDAR point clouds with a
  sensor view frustum; sight distance vs stopping distance; "automated speed" limits per curve/crest; some AV scenarios unsafe.
- Industry knows the FOV–range trade-off (FLIR: 50° lens ~67 m, 18° lens ~186 m pedestrian detection).
- => "A narrow long-range lens misses people on bends" is NOT new as a principle. What we add: it measured for pedestrians at
  night with thermal detection curves from real data, and the share of the line-of-sight limit each lens setup reaches.

## 3. Thermal cameras for night pedestrians: studied
- Lynred (Jobert et al. 2024, arXiv 2410.04928): thermal AEB camera requirements for the 60 km/h NHTSA case; QVGA 90 m, VGA 140 m.
- JRC + Lynred (Donà et al. 2025, TRR): thermal detection up to 150 m (~15 px), simulated safety benefit on rural roads,
  high-resolution thermal clearly better mainly at higher speeds.
- Our thermal model (real FLIR night data) is more pessimistic than both; checked with a 1.4x / 2x detector sensitivity.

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

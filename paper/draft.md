# Warn the driver or brake the car? What rural roads allow at real night-time pedestrian crash sites

> **Claim changed on 22 Dec 2026.** The first title said that about 1 in 3 crash sites are beyond *any* forward sensor. That is only
> true for a system that WARNS a driver (2.8 s, 3.4 m/s2). For a car that brakes itself the road is rarely the limit. See 4.0.

*Working draft for Accident Analysis & Prevention. Results marked [study1] are filled in when run study1 is finished.*

Saga Dileep Sai, RWTH Aachen University (M.Sc. Robotic Systems Engineering), independent research.

## Abstract (to write last)

## 1. Introduction

**The problem.** Pedestrians are hit far more often in darkness than in daylight. In the United States, fatal pedestrian crashes
are about four times more likely in the dark than in daylight (Sullivan & Flannagan, 2002), and most of the rise in pedestrian
deaths since 2010 happened in darkness (NCHRP Report 17-97, 2025). In Germany, 366 pedestrians were killed in 2022, 92 of them
outside built-up areas, where the risk of a crash being fatal is higher because cars drive faster (DVR, 2023).

**Sensors do not solve it yet.** Pedestrian automatic emergency braking (AEB) lowers pedestrian crash rates overall, but on unlit
roads at night equipped and unequipped vehicles showed no difference in crash risk (Cicchino, IIHS, 2022). In IIHS night tests,
most systems that perform well by day perform poorly in the dark (IIHS, 2022). Work on better night sensing, such as thermal
cameras (Donà et al., 2025), is tested on flat test tracks with open sight.

**The gap.** Sensor work asks how far a sensor can *detect* a person. The best-known estimate of what ideal sensors could prevent
(Combs et al., 2019: nearly 5,000 US pedestrian deaths) treats 63 dart-outs from behind obstructions as unavoidable and leaves out
stopping distance; curves, hills and vegetation do not appear. An early field study measured daytime sight distance at 95 rural
pedestrian crash sites in New Mexico (Hall 1981, cited in FHWA-SA-04-008): 85% had at least 1,000 ft (305 m). We found no study that
measures, for a whole region, how far the *road* lets a car see at the places where pedestrians are hit at night. On a rural road, crests, bends, trees and buildings can hide a person until the
car is closer than its stopping distance. Then no detector, however good, can warn a driver in time; whether the car itself could still
stop depends on how fast it reacts and how hard it brakes. Sight-distance research measures the
road with laser data (Castro et al.; Gargoum et al.; Gouda et al., 2021) and has linked sight distance to crash frequency at
intersections (Yang & Zhou, 2024) and curves, but not to pedestrian crashes at night and not as a limit for vehicle sensors.

**This paper.** We measure, at every night pedestrian injury crash on rural main roads in North Rhine-Westphalia (NRW), Germany,
2019-2025, how early a person standing at that spot could first be seen from an approaching car, using free 1 m airborne laser
height models and OpenStreetMap. From this we derive:

1. the share of crash sites where the road allows (a) a warned driver and (b) a car that brakes itself to stop in time, by speed and at
   the legal speed limit;
2. a *sight-safe speed* per site, the highest speed at which a warning in time is physically possible, compared with the limit;
3. whether hidden spots carry higher crash odds than random spots on the same kind of road (case-control);
4. the field of view and resolution a forward sensor needs to reach this physical ceiling;
5. a three-way split of crash sites by what could have prevented them: hidden by the road (only lower speed or changes to the road
   help), limited by headlights (a night sensor such as thermal, radar or lidar could have warned), or visible in headlights.

The method is checked with an independent second line-of-sight algorithm, with the full laser point cloud under the trees, and
with Street View ratings.

## 2. Related work

**Night pedestrian risk.** Darkness raises pedestrian risk strongly (Sullivan & Flannagan, 2002, 2008); the risk rises with posted
speed (Sanders et al., 2022) and on rural roads the fatality rate is higher even where crashes are fewer (LTRC FR 674, 2022).

**Vehicle sensing at night.** Real-world AEB effectiveness at night (Cicchino, 2022); IIHS night ratings (2022); thermal cameras
(Lynred, 2024; Donà et al., 2025: VGA thermal detects to ~150 m on a flat track). None of these accounts for road geometry.

**Sight distance from laser data.** Mobile and airborne LiDAR sight-distance methods (Castro; Gargoum, El-Basyouny et al.; SiDAL;
Agina 2021); AV sensor sight on curves and crests (Khoury 2019; Gouda et al., 2021: 18 km, object on the lane, no pedestrians,
no night); intersection sight distance and crash frequency (Yang & Zhou, 2024: 230 intersections; Iowa LiDAR study confirmed 90%
of line-of-sight obstructions in the field).

**Case-control designs for pedestrian crash locations.** Moudon et al. (2008) on state routes in King County, WA; matched designs on
rural highways (India, 2023) and road segments. We follow this design with random road spots as controls.

**What is new here:** a physical ceiling for forward sensing measured at real night pedestrian crash sites, statewide; the
sight-safe speed versus the legal limit; and sensor requirements derived from that ceiling.

## 3. Data and method

### 3.1 Data
- Crashes: Unfallatlas (Federal and State Statistical Offices), injury crashes 2019-2025 with coordinates (EPSG:25832), pedestrian
  involvement and light condition; darkness only. Licence: Datenlizenz Deutschland Namensnennung 2.0.
- Terrain: DGM1 (ground) and DOM1 (surface incl. trees and buildings), 1 m grid, Geobasis NRW; 3D-Messdaten point cloud (all returns).
- Roads and settlements: OpenStreetMap via Geofabrik (primary, secondary, tertiary roads; residential, commercial, industrial and
  retail land).

### 3.2 Site selection
Crash within 20 m of a main road and outside settlement land plus 25 m. Every selection step is counted (funnel, Table 1).
The approach of 450 m is followed along the road through junctions (turns up to 45 degrees). Town-edge sites, where the approach
starts inside a settlement, are kept and reported separately.

### 3.3 Line of sight
Eye at 1.1 m, person 1.6 m (head) and 1.0 m (hip), standing 3.75 m from the centre line on either side, car in its lane; both
directions of travel. A sight line is open if no obstacle exceeds it by more than 0.3 m, ignoring 3 m at each end. On the road
(+-5 m) the surface is taken as ground (no canopy, no vehicles). First-sight distance: the largest distance at which the person
is visible within +-40 degrees of the heading.

### 3.4 Stopping need and sight-safe speed
R(V) = V t + V^2 / (2a), t = 2.8 s (2.5 s reaction + 0.3 s system), a = 3.4 m/s^2: 110 m at 70 km/h, 191 m at 100 km/h, 257 m at
120 km/h. Sight-safe speed: the V with R(V) = first-sight distance.

### 3.5 Case-control
Controls: 1,500 random spots, uniform per metre of the same road classes, same rules. Logistic regression: crash vs control on
"hidden at the legal limit", adjusted for log distance to the nearest settlement, local slope, road class and speed limit.
Odds ratios refer to road length, not to pedestrian exposure (see limitations).

### 3.6 Sensor requirement
Bearing of each warnable person when the car is at stopping distance; field of view covering 80/90/95% of them; horizontal pixels
so a 1.7 m person is 16 px (JRC VGA, >80% confidence) or 11 px tall at that distance.

### 3.7 Road, headlights or sensor?
For a headlight reach H, a site is *road-hidden* if first sight < stopping need, *light-limited* if the road allows a warning in
time but H does not, and *headlights enough* otherwise. H is swept (40, 60, 80 m for low beam, 150 m for high beam) because
real reach depends on beam, clothing and driver; high beams are rarely used (3.1% of night distance overall, 25.4% on empty rural
roads; Mefford et al., UMTRI 2006; 18% of isolated vehicles observed, Reagan et al., IIHS 2016).

### 3.8 Validation
- Second algorithm: exact traversal of every 1 m cell crossed (no sampling step) on 100 sites: 99.8% of frames agree, first-sight
  distance differs by 0.4% on average, 2 of 716 cases change at 100 km/h (loscheck1).
- Trees over the road: worst case (all canopy blocks) 30-32% vs 65-73% warnable at 100 km/h; the laser point cloud (all returns)
  on 40 sites gives 73% [62-82]: the view under road canopy is mostly open (pointcloud1).
- Street View ratings: [to do, one rater twice, two weeks apart].

### 3.9 Who brakes?
Stopping distance is drawn from published distributions (lognormal reaction time, normal deceleration), as in reliability studies of
sight distance (Liu et al., 2026). Outcome: probability that the car can stop if it reacts as soon as the road shows the person.

| Case | Reaction | Deceleration | Source |
|---|---|---|---|
| Driver, design values | 2.5 + 0.3 s | 3.4 m/s2 | AASHTO; 0.3 s warning delay (ours) |
| Typical driver | 1.5 +- 0.4 s | 4.2 +- 0.6 m/s2 | Lerner 1995, Fambro 1997, via Liu 2026 |
| Partly automated car | 1.8 +- 0.9 s | 4.8 +- 1.6 m/s2 | Liu 2026 |
| Automatic braking | 0.7 +- 0.5 s | 6.0 m/s2 | Liu 2026; Utriainen 2020 |

Second case: the car reacts only once the person steps onto the road (rule of Utriainen, 2020; walking speed 1.2 m/s). Lane 3.5 m, car
1.8 m wide and centred: a person from the near edge is in the car's path after 0.7 s, from the far edge after 3.6 s.

## 4. Results [study1]
### 4.0 First answer from crashes1 (198 sites; to be replaced by study1)
Probability that the car can stop, perfect sensor, 95% interval over sites:

| Reacts when the road shows the person | 70 km/h | 100 km/h | 120 km/h |
|---|---|---|---|
| Driver, design values | 89% [85-92] | 67% [61-73] | 54% [47-60] |
| Typical driver | 95% [93-97] | 82% [77-86] | 70% [65-75] |
| Partly automated car | 94% [91-96] | 80% [77-84] | 69% [64-73] |
| Automatic braking | 99% [98-100] | 94% [91-96] | 87% [83-90] |

| Automatic braking, reacts only when the person steps out | 50 km/h | 70 km/h | 100 km/h |
|---|---|---|---|
| from the far edge | 99% | 97% [96-97] | 86% [83-88] |
| from the near edge | 0% | 0% | 0% |

So three different limits: the ROAD limits a warned driver, hardly limits automatic braking, and for a person stepping out from the
near edge neither road nor sensor is the limit but knowing the INTENTION early. Unclear yet: which case the real crashes were
(the Unfallatlas does not say from which side the person came).
44% of our sites have at least 305 m of sight, against 85% in Hall's New Mexico sample (daytime, other landscape, other target height).

- Table 1: funnel.  Table 2: warnable share by speed and at the legal limit (all, open country, town edge, control spots).
- Figure 1: share warnable vs speed, crash sites vs control spots.  Figure 2: sight-safe speed vs legal limit per site.
- Table 3: case-control odds ratios.  Figure 3: sensor field of view and pixels needed.
- Earlier runs for context: crashes1 (198 sites): 69% [64-74] warnable at 100 km/h; same-road spots 150 m away: no difference
  (-2.6 points [-8.5, +3.3]); 82% on flat ground (0-2% slope) down to 52% on steep ground (>13.6%).

## 5. Discussion (to write)
Main point: at rural speeds the road leaves too little sight for *warning* at about 1 in 3 sites, but enough for *automatic braking* at more
than 9 in 10. EU type approval for AEBS (UN R152) is aimed at urban driving, and the US rule asks for pedestrian AEB only below 73 km/h.
Policy: night speed limits where the sight-safe speed is below the limit. German law already asks drivers to be able to stop within the
visible distance (StVO section 3(1)), so the sight-safe speed has a legal counterpart. Industry: sensor field of view and range requirements.
Test protocols: night tests on flat tracks overstate what sensors can achieve on real rural roads.

## 6. Limitations
- No pedestrian exposure data: odds ratios are per road length.
- Static scene: no glare, weather, moving people or driver behaviour; the result is what the road allows, not what happened.
- Airborne data: obstacles under trees partly unseen (checked with the point cloud on 40 sites); leaf-off flights.
- Today's OpenStreetMap for crashes back to 2019; crash coordinates are approximate.
- One German state so far, rural main roads only.
- The sight-safe speed is not a new concept (Gouda 2021; Megat-Johari et al. 2023, maximum speed from available sight distance);
  new is its use at night pedestrian crash sites.

## AI use statement
AI assistance (Anthropic Claude) was used for code, literature search and drafting. All results come from the published code and
data and were checked by the author.

## References (to complete)
- Sullivan, J.M., Flannagan, M.J. (2002, 2008). UMTRI; Trends in fatal U.S. crashes in darkness 1990-2006.
- National Academies (2025). Improving Pedestrian Safety at Night (NCHRP 17-97).
- Cicchino, J. (2022). IIHS: pedestrian AEB and crashes by light condition.  IIHS (2022). Night pedestrian AEB ratings.
- DVR (2023). Blickpunkt Fussverkehr (Destatis figures 2022).
- Donà, R. et al. (2025). Thermal cameras and their safety implications for pedestrian protection. TRR 2679(3).
- Gouda, M. et al. (2021). Automated assessment of infrastructure preparedness for autonomous vehicles. Autom. Constr. 129, 103820.
- Yang, F. (2024). A GIS and LiDAR-based method for automated sight distance measurement and quantitative safety assessment. Auburn.
- Moudon, A.V. et al. (2008). The risk of a pedestrian collision occurrence: a case-control study, King County, WA.
- Combs, T.S. et al. (2019). Automated vehicles and pedestrian safety. Am J Prev Med. doi:10.1016/j.amepre.2018.06.024
- Hall (1981), pedestrian crash sites in New Mexico, as cited in FHWA-SA-04-008 (2004). [get the original]
- Megat-Johari, M.-U. et al. (2023/24). Safety evaluation of available stopping sight distance using LiDAR. doi:10.2139/ssrn.4710642
- Graubohm, R. et al. (2023). Occlusions in urban environments and AV speed decisions. ITSC. doi:10.1109/ITSC57777.2023.10422457
- Utriainen, R. (2020). Potential impacts of automated vehicles on pedestrian safety. doi:10.1080/15472450.2020.1845671
- Liu, Gargoum, Sayed (2026). Vehicle automation and highway design, 3D reliability. AAP 229, 108444. doi:10.1016/j.aap.2026.108444
- Sanders, R. et al. (2022). [check exact reference via NCHRP report].

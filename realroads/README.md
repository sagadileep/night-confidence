# Line of sight on real roads

How far ahead can a driver first see a pedestrian standing at the edge of a real rural road?

* **Data:** Geobasis NRW 1 m laser height models: DGM1 (ground) and DOM1 (surface incl. trees and buildings),
  Datenlizenz Deutschland Zero 2.0; roads and buildings from OpenStreetMap (ODbL). Downloaded in Colab, not stored here.
* **Roads:** primary / secondary / tertiary, chained into routes that follow the road through junctions (turns ≤ 45°).
* **Pedestrians:** every ~60 m, random side, 3.75 m from the centre line, only where their spot and the whole 450 m approach
  are outside towns: not in OSM residential / commercial / industrial / retail land (+25 m), like "innerorts" in German
  traffic law; farmsteads between towns stay rural. The car approaches in the right lane.
  (realroads1 judged whole road pieces by their midpoint and kept almost nothing; realroads2 called a road "in town" near
  any 3 buildings and cut most rural roads at farmsteads. Both superseded by realroads3.)
* **Sight:** eye 1.1 m → head 1.6 m or hip 1.0 m, blocked if the surface rises above the line (0.3 m tolerance,
  3 m skipped at each end). Inside the road corridor (OSM roads ± 5 m) the surface is taken as ground, because the
  laser surface above a road is often the tree canopy over it.
* **Same analysis as the simulator** (`carla_sim/analyze_run.py`): line-of-sight limit and thermal camera options vs speed,
  95 % bootstrap over routes.

Known limits: summer/winter foliage and parked vehicles are as the laser scan saw them; fences, signs and guard rails thinner
than about 1 m are missed; the 1 m grid gives about ±5 % on tight bends (see tests).

Run: `realroads_colab.ipynb` in Colab (CPU). Tests: `python realroads/tests/test_los_real.py`, `python realroads/tests/test_region.py`.

## Real crash sites (run `crashes1`, `crashes.py`, `crashes_colab.ipynb`)
The earlier runs place people evenly along rural roads. This run tests the same line of sight at the places where pedestrians were
actually hit in darkness: Unfallatlas crashes in NRW 2019-2025 with a pedestrian involved and light condition "darkness", within 20 m
of an OSM primary/secondary/tertiary road and outside towns (same rule as before), at most 500 sites in a fixed random order.
The coordinate has no side or direction, so each site is tested from both directions with the person at both road edges.
Controls: spots 150 m before and after on the same road and direction, so crash spots are compared with their own road.
Every filter step is counted in `funnel.json`.
Limits: today's OpenStreetMap is used for crashes back to 2019; the crash coordinate is snapped to the road section by the police
data, so it can be off by some metres.
Data: Unfallatlas, Statistische Ämter des Bundes und der Länder (Datenlizenz Deutschland Namensnennung 2.0);
OpenStreetMap contributors via Geofabrik (ODbL); Geobasis NRW height models (dl-de/zero-2-0).

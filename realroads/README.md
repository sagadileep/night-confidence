# Line of sight on real roads

How far ahead can a driver first see a pedestrian standing at the edge of a real rural road?

* **Data:** Geobasis NRW 1 m laser height models: DGM1 (ground) and DOM1 (surface incl. trees and buildings),
  Datenlizenz Deutschland Zero 2.0; roads and buildings from OpenStreetMap (ODbL). Downloaded in Colab, not stored here.
* **Roads:** primary / secondary / tertiary outside built-up areas (maxspeed ≥ 70 if tagged, ≤ 3 buildings within 150 m),
  chained into routes that follow the road through junctions (turns ≤ 45°).
* **Pedestrians:** every ~60 m, random side, 3.75 m from the centre line; the car approaches 450 m in the right lane.
* **Sight:** eye 1.1 m → head 1.6 m or hip 1.0 m, blocked if the surface rises above the line (0.3 m tolerance,
  3 m skipped at each end). Inside the road corridor (OSM roads ± 5 m) the surface is taken as ground, because the
  laser surface above a road is often the tree canopy over it.
* **Same analysis as the simulator** (`carla_sim/analyze_run.py`): line-of-sight limit and thermal camera options vs speed,
  95 % bootstrap over routes.

Known limits: summer/winter foliage and parked vehicles are as the laser scan saw them; fences, signs and guard rails thinner
than about 1 m are missed; the 1 m grid gives about ±5 % on tight bends (see tests).

Run: `realroads_colab.ipynb` in Colab (CPU). Tests: `python realroads/tests/test_los_real.py`, `python realroads/tests/test_region.py`.

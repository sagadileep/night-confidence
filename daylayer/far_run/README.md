# The far run

**Done on 29 December 2026, not passed.** The present version stays. Result: end of `../animals/RULES7.md`, numbers in `results`. Do not run it again as it is.

Teaches the animal detector small animals far away, on new roads. Rules and marks were written before it started: `../animals/RULES7.md`.

1. `road_prep.py road_data roads4.npz rwth rlivit` makes the new teaching roads (7,389 pictures, stay on the laptop), `films.py` unpacks the films for it.
2. `drop4.json`: 33 pictures left out after looking at every find of the present detector: real dogs on a lead, or doubtful.
3. `START_FAR_RUN.bat`: 6,000 steps, about 80 minutes. It can be stopped and started again. If the Iron Rein run is on the graphics card, it waits and then starts by itself. It also needs `mix.py`, `teach2.py`, `hard.py`, `compose.py`, `second.py`, `see3.py`, `steady.py` and `too_alike.json` from `../animals`, and the paint run.
4. `far_run_colab.ipynb` (`far_colab.py`): the same run on Colab, GitHub only. Save points go to the branch `ckpt/far1`, the pictures come from the temporary branch `ckpt/far1-in`, which is deleted afterwards.
5. `b2_prep.py` packs the exam roads `xt_B2`. They are never taught.

The roadside pictures of RWTH Aachen are CC BY-NC 4.0: a detector taught with them may not be used commercially.

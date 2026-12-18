# Night Confidence in CARLA (Unreal Engine driving simulator)

The same drive rendered twice per frame, at night and by day, from exactly the same position:
the night view gets a faint daytime layer of the same road (static scene only) and calm amber frames
around people, and the script measures when each person becomes visible to the eye vs when the frame appears.

## Setup (Windows)
1. CARLA 0.9.15 package + AdditionalMaps_0.9.15 (for Town07), unzipped to e.g. `C:\CARLA`.
2. Python 3.10, then: `py -3.10 -m pip install carla==0.9.15 numpy opencv-python`
3. Start the simulator: `C:\CARLA\CarlaUE4.exe -quality-level=Epic -RenderOffScreen`
   (with a 4 GB GPU, if it crashes, use `-quality-level=Low`).
4. In another Command Prompt, in this folder:
   - `py -3.10 nc_carla.py --test`  -> three test images in `out\` (check darkness and alignment)
   - `py -3.10 nc_carla.py`         -> `out\night_only.mp4`, `out\night_confidence.mp4`, `out\side_by_side.mp4`, `out\results.json`

Options: `--speed 70`, `--seconds 24`, `--alpha 0.45` (day layer strength), `--night-ev 7.5` (lower = brighter night),
`--start N` (another start point on the map), `--detect-range 150`.

Hazard frames use the simulator's ground truth for people; it stands in for the thermal detector that was
measured on real night data elsewhere in this repo (eval/).

## Runs on Colab (GitHub only, no Google Drive)

Open `carla_sim/nc_run_colab.ipynb` in Colab, set `RUN` (the job list is `carla_sim/runs/<RUN>.json`) and Run all.
The token comes only from Colab Secrets (`GITHUB_TOKEN`, fine-grained, Contents = Read and write on this repo).
After every finished job the progress is saved to the branch `ckpt/<RUN>` (one commit, replaced each time); any Google
account that opens the notebook later continues from there. When all jobs are done the small result files
(`results.json`, `frames.csv.gz`, `summary.json`) go to `main` under `carla_sim/results/<RUN>/` and the branch is deleted.
Test of this system: `bash carla_sim/tests/test_ghrun.sh` (local bare repo as GitHub).

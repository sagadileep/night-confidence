# Day layer: the night road with a daytime film of the same road

The original Night Confidence idea: at night, show the road as it looks by day (about 40-50 %),
with tonight's real cars, people and bikes kept sharp on top.

**Data:** Oxford RobotCar via TCLoc mini (Hugging Face `mkaspr/tcloc-oxford-robotcar`, CC BY-NC-SA 4.0):
600 m of central Oxford driven at night (1 Sep 2015, 21:44) and the next morning, with camera poses,
calibration and stereo depth.

**How it works** ([daylayer.py](daylayer.py), [render_daylayer.py](render_daylayer.py)):
1. For each night frame, the daytime frame from the same spot (GPS/UTM).
2. SuperPoint + LightGlue match points between the day and night images; the day depth lifts them to 3D;
   PnP + RANSAC gives the exact night camera pose relative to the day camera (100-200 inlier matches).
3. The day image is re-projected with its depth into the night camera.
4. Smooth 30 fps: in-between frames are rendered by re-projecting the two neighbouring night keyframes
   (2.6 per second) with depth to the interpolated camera pose, like a game engine.
5. Blend: night base, day layer at 42 %, only on static scene. Day cars/people/bikes and the sky are masked out
   (YOLOv8-seg), night cars/people/bikes are kept untouched.

**Limits of this first version:** smearing near the car where stereo depth has holes; some ghosting at the edges
of close parked cars; a few sky patches left. It runs offline (about 1 s per frame on a CPU), not yet live.

# Day view, version 3: seen from above and behind the car
Run after v2, in the same folder: `dv_prep2.py night`, `dv_prep2.py day`, `dv_tracks.py`, `check.py`, `dv_film3.py`.
`raster.c` is built with `gcc -O3 -march=native -ffast-math -shared -fPIC raster.c -o raster.so -lm`.
Street: real daytime photos. People and bikes: cut from tonight's camera. Parked cars: generic 3D cars at measured positions.
Offline, one recorded street, not a driving aid. Data: Oxford RobotCar via TCLoc mini (CC BY-NC-SA 4.0); the video is not in this repo.

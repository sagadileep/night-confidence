# Test on another car: getting only the night pictures

The dataset "Seeing Through Fog" (Ulm) is about 580 GB. `get_night_fog.py` reads the table of contents of the big zip and fetches only thermal, radar, camera, labels and speed of the 5,803 night moments on the dataset's own lists. Tested with a small password-protected imitation (120 of 120 files identical), not yet on the real server.

The password is typed on the own computer and not saved. The data is not uploaded anywhere: its [terms](https://raw.githubusercontent.com/princeton-computational-imaging/SeeingThroughFog/master/terms_of_use.txt) forbid passing it on.

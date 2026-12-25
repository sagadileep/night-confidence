**Result: [RESULT.md](RESULT.md)** · [Rules](RULES.md)

# Test on another car: getting only the night pictures

The dataset "Seeing Through Fog" (Ulm) is about 580 GB. `get_night_fog.py` reads the table of contents of the big zip and fetches only thermal and camera pictures (plus the small files: radar, labels, speed, weather) of the 5,803 night moments on the dataset's own lists. The pictures lie in zips inside the big zip; the program reads both layers. The table of contents was read from the real server on 25 December 2026. All 11,585 night pictures arrived without a broken file.

The password is typed on the own computer and not saved. The data is not uploaded anywhere: its [terms](https://raw.githubusercontent.com/princeton-computational-imaging/SeeingThroughFog/master/terms_of_use.txt) forbid passing it on.

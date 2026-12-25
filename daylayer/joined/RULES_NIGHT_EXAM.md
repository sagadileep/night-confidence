# Night exam on drives never used before. Rules, written before any detector has looked at them (25 December 2026)

- **Drives:** all night drives of DSERT-RoLL that were never used for training, choosing or testing: 15 in snow, 9 in heavy rain, 8 dry. List: [night_exam_drives.json](night_exam_drives.json). Chosen only by light (dark sky) and by not having been used. Drives by day are left out: this project is about night. The rain drives are from the same evening as earlier ones; the snow is new weather for every detector.
- **People** are labelled in 6 of the snow drives (223 moments, 11 people). The other 26 drives have no labelled person and count false alarms.
- **Frozen:** detectors as they are, weights learned once on the ten old drives, nothing changed after seeing a result. One try.
- **Test 1, snow:** people found inside the thermal picture up to 60 m, at 1 false alarm in 10 pictures on the 15 snow drives, same scoring as before. **Passed** if everything joined is at least as good as the two thermal detectors together.
- **Test 2, false alarms with the alarm limit fixed beforehand** (the limit of the ten old drives, as in a real car): **passed** if at most 1 false alarm in 10 pictures over all 32 drives. People found with this fixed limit are reported too.
- Labels are taken as they are. Unlabelled people count as false alarms for every method.
- 11 people are few. The range by drawing drives again is reported.

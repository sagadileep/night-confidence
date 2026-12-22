# Camera against thermal in the dark: rules, written before the first result
Data: DSERT-RoLL. All drives with a mean camera brightness below 45 of 255 (night), any weather, that have a labelled person within 60 m.
Pictures: every 3rd (about 3 per second). People: labelled pedestrians and bikes (the box includes the rider) within 60 m whose box lies inside both cameras' pictures.
Found: a detection with an overlap (IoU) of at least 0.3 with the labelled box, one detection per person.
Detectors: camera = YOLO11l (general, not trained on this data), at 1280 pixels wide (a person at 40 m is still about 40 pixels tall); also with the picture brightened by software.
Thermal = our own YOLOv8s trained on other thermal cameras. None has seen this dataset.
Fair setting: each detector's threshold is set so that it gives the same number of false alarms, 1 in 10 pictures.
Also shown: the plain threshold 0.25. Ranges 0-15, 15-30, 30-60 m. Uncertainty: resampling whole drives.
Changed before any detector was run: the limit was 15 at first, which left only 3 drives. Drives below 15 are also reported apart.
Two of the 13 drives were recorded in daytime rain (13:18 and 15:41), so they are left out: 11 drives.
Added after seeing the first result: camera and thermal together (found by the brightened camera or by thermal), each with half of the allowed false alarms, so the total stays 1 in 10 pictures; and dry against rain. These two are looking back, not planned.
Corrected after the first result: drive 2025_04_01_15_38_05 is daytime (15:38, under a bridge), overlooked when the daytime drives were removed. It is left out by the same rule: 10 drives. With it the totals were camera 40 %, brightened 47 %, thermal 58 %, together 64 %.

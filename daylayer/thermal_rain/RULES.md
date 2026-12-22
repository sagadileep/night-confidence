# Teaching the thermal detector rain: rules, written before the run

**Question:** does training with rain help finding people in night rain, and does it stay as good on dry nights?

**Two detectors, same start, same number of training rounds, same dry pictures:**
- **A (control):** YOLOv8s from general pictures, trained on FLIR (USA, dry) and on the dry drives of DSERT-RoLL (Korea).
- **B (rain):** the same, plus the daytime rain and fog drives, plus faded copies of dry pictures that imitate how rain washes out heat.

A shows what comes from simply knowing this camera. Only the difference B minus A counts as "learned rain".

**Never used for training:** the 10 night drives of the night count (`../v9/night_count`), and every drive recorded within 10 minutes of one of them.
The people in the training rain are all recorded by day; a few night rain drives without people are also in it. Test rain is all night. The test drives are the same ones as in the night count, so they are new to the detectors but not to us.

**Score:** exactly as in the night count (`../v9/night_count/score.py`): people and bikes within 60 m, overlap 0.3, 1 false alarm in 10 pictures.

**Passed if:** in night rain B finds at least 30 % (before: 4 %) and more than A, and on dry nights B is not more than 3 points below A.
**Weak from the start:** only 3 rain test drives with 55 people, recorded on one evening. A pass is a good sign, not proof.
The last training round is used, not the best one on the test.

The trained detector (B.pt) is stored with the results for research, not for commercial use: it learned from Teledyne FLIR ADAS and DSERT-RoLL pictures, whose terms apply.

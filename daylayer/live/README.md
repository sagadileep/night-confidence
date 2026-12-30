# Live: the system keeps up with a night drive

![Screen of the live program](../../docs/live_screen.jpg)

A recorded night drive arrives in real time, 10 pictures a second, just as the cameras and the radar would deliver it. The program always works on the newest picture. If it cannot keep up, pictures are skipped, and the screen counts them.

**What runs:** the current system ([86% of the people on ten dark drives](../joined/README.md)): two thermal detectors, the normal camera's detector, radar, joining, memory. `brain.py` gives exactly the same finds as the tested program (`check_same.py`, four drives, 173 pictures, no difference). The weights for each drive never learned from that drive.

**On the screen:** a clear view (tonight's own camera picture, brighter; where it is black, shapes from the heat picture), people with distance, vehicles with distance and speed, the place where we would stop, memory from above, and a live meter: how long from picture to screen, and how far we drive meanwhile.

**Your own colours:** every driver sets from how many seconds a danger turns yellow and red (keys Y H R F). It is saved. **Stopping has the last word:** red never starts later than the time this car needs to stop at this speed on this road, whatever the driver has set. In a first try the red limit was set down to 0.5 s, far too late to stop, so this lock was added.

## The calm eye cue

![The cue calls, he looks, it is silent](../../docs/live_cue.gif)

The system knows where the driver looks and calls only for the most urgent danger he has **not** seen: a soft light on that side, a few dots from his eyes to the place, a ring around the person. As soon as he has looked there it is silent (green dot). If he stays with something else for 3 seconds, or 1.5 seconds when it is red, it calls again. This also works for a person who is only remembered beside the car.

**His eyes: a normal webcam or the mouse** (the program asks at the start). `gaze.py` finds the face and both irises (three small models from Google's MediaPipe, Apache 2.0, converted to ONNX) and learns in half a minute, with 13 dots on the screen, where this driver looks. Five other dots measure how exact it is; if it is worse than 200 of 1600 pixels the mouse stays. If the camera cannot see his eyes, nothing counts as seen. The webcam picture is never saved and never sent. So far tested only with one test face whose irises were moved by a program (15 ms per picture, usual error 66 and 121 pixels in two runs). **First try with a real driver** (Dileep, 26 December 2026): usual error 46 of 1600 pixels, 13 ms per picture.

**With the mouse:** The program saves how long it took until he looked at each danger, so the cue can be tested with and without (key E). In the preview the driver is imitated by a program that looks 0.7 seconds after the cue. It says nothing yet about real people.

**Who gets the light?** Only people who can get in our way, from the bend of our way and how they walk (`way.py`). Everybody else gets a small quiet mark. Rules and both exams: [RULES_WAY.md](RULES_WAY.md).

**Can the light be believed?** It needs one very clear find or two pictures in a row. How often it is wrong: [LIGHT.md](LIGHT.md).

**A calm screen** (Dileep's decision): on the road there is only the light for the person who can get in our way, and a small quiet dot for others. Once the driver has looked, the light and the distance are gone and a small green dot stays. No boxes, and vehicles are marked only if the driver wants it (key V).

**An invisible circle around the danger** (Dileep's idea). A webcam is never exact, so his eyes only have to come inside a circle around the person. Its size: the person in the picture, who grows as he comes closer, plus 1.5 times the usual error of this webcam (45 to 150 pixels). The circle is never drawn: his eyes come inside, rest there for a moment, and the light goes out. The less exact the webcam, the longer he has to rest there (0.19 s at 46 pixels, 0.33 s at 140). If two circles lie over each other, only the closer person counts. Weak: with a bad setup the circle is so big that looking straight ahead can count as seen for a person near the middle.

![The light calls, then he has looked](../../docs/live_radius.jpg)

The setup now shows its error and can be repeated (R): the second one on the same day was three times worse (140 instead of 46 pixels).

**Does it help?** `eye_test.py` tests it, rules fixed before the first try: [RULES_EYE_TEST.md](RULES_EYE_TEST.md). First round that counts: **not decided**, 0.06 s earlier with the cue, within chance (9 pieces, one driver who knew them). `pack_eye_test.py` cuts the pieces. The second, better test (60 new scenes, each shown once): with the whole system he saw people 0.48 s earlier (0.93 instead of 1.41 s, chance 1.4 %) and missed nobody, but he also believed 2 of 3 false calls. By our rules that is **not decided**: [RULES_EYE_TEST2.md](RULES_EYE_TEST2.md) (`eye_test2.py`, `pack_eye_test2.py`).

**Made faster without losing people** (ten drives, 342 people): the normal camera's detector looks only at every second picture: 85.7 to 86.3% instead of 86.0%.

**Measured on Dileep's laptop** (RTX 3050, 26 December 2026, first version, one run of each drive):
- All three detectors, joining and memory: about 57 ms per picture. No picture had to be skipped by them.
- **The same finds live as in the test:** 61 of 75 labelled people, the tested program 59, on the same pictures (117 and 121 finds in all).
- **From picture to screen: 240 ms** (nine of ten under 290 ms). Drawing the screen took 106 ms of it, so about 7 % of the pictures were never shown.
- **After making the drawing lighter: 117 ms** (nine of ten under 129 ms, worst 226 ms), 13 runs, 1,695 pictures, none skipped.
- **First try of the eye cue** (Dileep with the mouse, same 13 runs): 17 dangers came up, he looked at 12 of them. Of these, 10 were called by the cue, and he looked 0.8 s later (middle value, 0.1 to 2.3 s). He already knew the drives and there was no run without the cue, so this shows that it works, not that it helps.
- **Then it felt a bit slow.** So now the cameras and the radar are read at the same time, and between two real pictures the screen shows up to two calculated ones: the picture is moved on the way it moved before. On ten drives the moved picture was closer to the real next one than a standing picture in nine of them, on the fast road it was no better. If the last guess did not help, it stands still. Finds come only from real pictures and stay exactly the same (`check_same.py`). On the laptop: 103 to 118 ms from picture to screen (middle values of six runs, before with the webcam 115 to 142), and Dileep finds it smooth.
- **Calm version on the laptop, with real eyes** (webcam error 79 of 1600 pixels): 7 runs, 876 pictures, 2 skipped, 112 ms from picture to screen. The light called for 3 dangers, he looked at all 3, after 0.2 to 0.7 s. Known drives.

**Not real yet:** the drives are recordings. Own speed and movement come from the recording, as a car knows them from its wheels. The grip for the stopping line is assumed (dry 7, wet 5 m/s²). Fast overtaking vehicles can be drawn a little beside their real place.

Files: `live.py` (program), `gaze.py` (webcam eyes; its three models come from the mediapipe package 0.10.18, converted with tf2onnx), `brain.py` (the system), `pack.py` (packs drives), drives from [DSERT-RoLL](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL), CC BY-NC 4.0.

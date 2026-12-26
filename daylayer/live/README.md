# Live: the system keeps up with a night drive

![Screen of the live program](../../docs/live_screen.jpg)

A recorded night drive arrives in real time, 10 pictures a second, just as the cameras and the radar would deliver it. The program always works on the newest picture. If it cannot keep up, pictures are skipped, and the screen counts them.

**What runs:** the current system ([86% of the people on ten dark drives](../joined/README.md)): two thermal detectors, the normal camera's detector, radar, joining, memory. `brain.py` gives exactly the same finds as the tested program (`check_same.py`, four drives, 173 pictures, no difference). The weights for each drive never learned from that drive.

**On the screen:** a clear view (tonight's own camera picture, brighter; where it is black, shapes from the heat picture), people with distance, vehicles with distance and speed, the place where we would stop, memory from above, and a live meter: how long from picture to screen, and how far we drive meanwhile.

**Your own colours:** every driver sets from how many seconds a danger turns yellow and red (keys Y H R F). It is saved.

**Made faster without losing people** (ten drives, 342 people): the normal camera's detector looks only at every second picture: 85.7 to 86.3% instead of 86.0%.

**Speed on Dileep's laptop:** not measured yet.

**Not real yet:** the drives are recordings. Own speed and movement come from the recording, as a car knows them from its wheels. The grip for the stopping line is assumed (dry 7, wet 5 m/s²). Fast overtaking vehicles can be drawn a little beside their real place.

Files: `live.py` (program), `brain.py` (the system), `pack.py` (packs drives), drives from [DSERT-RoLL](https://huggingface.co/datasets/jeongyh98/DSERT-RoLL), CC BY 4.0.

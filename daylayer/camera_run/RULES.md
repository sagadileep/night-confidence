# Our heat camera against a normal camera, on the same night pictures: rules, written before any normal picture was looked at (2 January 2027)
**Pictures:** the 1,889 night pictures of LYNRED's detection part. Heat and normal camera took them at the same moment. Streets and roads around Grenoble, mostly with street lights, which is good for the normal camera.
**Ours:** `three` (old, all2, med1 at 1,280 points, equal weight), finds already there from 31 December, heat picture 640 x 480.
**Normal camera, made as strong as we can without teaching it here:** picture 1280 x 960 (twice as sharp as the heat picture), looked at with 1,280 points by the two largest public detectors `yolo11l` and `yolo11x`, and by our own `yolov8s_daynight`, which learned from night pictures. Each alone, and all three joined in the same way as ours. **The best of these four counts for the normal camera**, chosen after the numbers are seen, which helps the normal camera.
**Count:** each camera on its own picture with its own labels of people as the makers gave them (the eye test is not used, it only looked at finds of the heat camera). Found = overlap over 0.1 or centre inside and height half to double. Every label counts once. Limits for each by itself: 1 false find in 100 pictures, and 1 in 10. A find on a labelled rider or bicycle is not false.
**Second count:** only people who are labelled in both pictures (labels brought together with the makers' camera data), so that both are asked for the same people.
**Marks:**
1. At 1 false find in 100 pictures ours finds at least 20 people in 100 more than the best normal one.
2. Also at 1 in 10 at least 10 more.
3. Both also in the second count.
4. Uncertainty: pieces of 20 pictures drawn again, 1,000 times; the lower end (5 %) of the gain at 1 in 100 is above 10.
**If it fails** it goes on the page too, or the comparison with the normal camera leaves the page.
**Weak points:** our limit for the heat camera and our choice of three detectors were made on these pictures, so ours has a home advantage. The normal detectors never learned from this camera, two of ours neither (they learned from other heat cameras), and none saw these pictures. Four drives, mostly lit.

# The system on another car, in another country (25 December 2026)

4,437 night moments from northern Europe: clear, light fog, dense fog, snow. 5,286 labelled people up to 60 m. Other cameras, other radar than everything before. Fog was new for the system. [Rules](RULES.md), written before each count.

People found, 1 false alarm in 10 pictures for every method:

| | All | Clear | Light fog | Dense fog | Snow |
|---|---|---|---|---|---|
| Both thermal detectors, as they are | 40% | 38% | 36% | 38% | 42% |
| Joined, as set up in Korea, nothing learned | 51% | 50% | 49% | 53% | 56% |
| Normal camera alone | 75% | 67% | 70% | 82% | 81% |
| Joined, first version for this car | 70% | 64% | 63% | 70% | 75% |
| **Joined, second version for this car** | **81%** | **78%** | **76%** | **85%** | **86%** |

## What happened
1. **Test 1 passed.** Nothing learned here, joining still beats the thermal pair (51% against 40%).
2. **Test 2 failed.** Everything together was worse than the normal camera alone. Reason: people close together were melted into one find.
3. **Repaired and tested again: passed.** 81.4% against 75.0% for the normal camera alone, gain 4.6 to 8.5 points when the recordings are drawn again, better in every weather. The repair was developed on the learning part only. But it was made because of the failed test, so this is weaker proof than a first try.

## Where the gain really comes from
We ran the second version once more **without the thermal camera**. It still found **81.0%**.

So on this car nearly all of the gain comes from judging the normal camera's finds better (does the size fit the distance, is it inside a car, are there radar echoes), and **the thermal camera adds only about 0.4 points**. In clear nights it adds 2.5 points, in light fog it costs 4.

Likely reasons, not proven:
- 64% of these pictures are from cities, mostly with street lights. There a good normal camera sees people. On the ten Korean drives the same kind of camera detector found 42%, and there the thermal camera carried the system.
- Our thermal detectors never saw a picture of this thermal camera. They find much less here than in Korea (40% against 81%).
- The labels were made mainly from the normal camera and the laser. People only the thermal camera sees may have no label and count as false alarms.

## Still weak
- **Closer than 15 m** the normal camera alone is better: 87% against 85%.
- Light at the place and radar bring nothing measurable here (0.4 and 0.0 points). In dense fog radar helps the thermal camera (68% to 75%), but that is only 230 people.
- With the alarm limit fixed beforehand, as in a real car: 75% of the people, 4 false alarms in 100 pictures (normal camera alone: 68%, 5 in 100).

## Read with care
- The two cameras do not take their pictures at the same moment. Turning is corrected, and every method may be 1.2 degrees off to the side. By pure luck this "finds" 8% (camera alone 7%).
- Single pictures: memory, tracking and warning time are not tested.
- The pictures stay on Dileep's laptop. Nobody has looked at them by eye. Only numbers are published.

Data: M. Bijelic, T. Gruber, F. Mannan, F. Kraus, W. Ritter, K. Dietmayer, F. Heide, "Seeing Through Fog Without Seeing Fog: Deep Multimodal Sensor Fusion in Unseen Adverse Weather", CVPR 2020.

Code: `finds.py` (detectors), `geometry.py` (lens), `count.py` (first test), `join2.py` (second version). Numbers: [results](results/).

---
# Teaching the thermal detector this camera: failed (26 December 2026)

Rules: [RULES_TEACH.md](RULES_TEACH.md), written before. 926 clear-night pictures, 28 minutes on Dileep's laptop. 1 false alarm in 10 pictures:

| People found | All | Clear | Light fog | Dense fog | Snow |
|---|---|---|---|---|---|
| Thermal alone, before | 45% | 42% | 41% | 76% | 49% |
| Thermal alone, taught | 42% | 33% | 40% | 74% | 49% |
| Everything, before | **81%** | 76% | 77% | 88% | 86% |
| Everything, taught | 80% | 74% | 73% | 88% | 85% |
| Control, no thermal camera at all | 82% | 77% | 80% | 86% | 85% |

**All three pass marks were missed** (at least 10 points more alone, everything better, no weather worse by more than 1 point). The taught detector is not taken into the system. The weights here come from the smaller kept-back part, so the numbers differ a little from the table above.

## Why (looked at on the kept-back learning pictures, 417 pictures, 587 people)
| At detector strength 0.5 | People found | False alarms |
|---|---|---|
| Before | 346 | 215 |
| Taught | 341 | **107** |

So the teaching did change something: about the same people with **half the false alarms**. But the test allows only about 42 false alarms in these 417 pictures. Of the 107 that are left, 37 stand next to a labelled person, only further to the side than the test allows, and in 4 more the normal camera sees a person too. They are probably real people, counted as wrong because the two cameras are not in step. They use up nearly the whole allowance, so the taught detector cannot show more in this test.

**What this means**
- By the published rules it failed, and that stays. The explanation was found afterwards and is not a second result.
- With these two cameras out of step, this dataset cannot judge a thermal camera precisely. We stop tuning here instead of bending the test.
- On this car, with mostly lit streets and a good normal camera, the thermal camera does not add people to the system.

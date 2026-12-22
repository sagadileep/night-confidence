# Memory test with a real detector: the rules, written before the run (22 December 2026)

**Question.** When the front camera loses a person who is still near the car, does the memory know where that person is,
on drives it has never seen?

**Data.** All 103 PandaSet drives. Every second drive (sorted by number) is an **exam** drive, the others are **practice** drives.
Drive 063 was used to build the San Francisco film, so it is moved to practice. 53 practice, 50 exam drives.
The exam half was used once before, for the test with simulated camera noise (daylayer/memory_test); no detector had been run on it.

**What the system gets.** The front camera picture and the laser points. People are found by YOLO11l-seg, with the settings of the film. Labels are used only for scoring.

**Order.**
1. The Colab run finds people in all drives and stores them. It does not score the exam drives.
2. The memory may be improved on the practice drives only.
3. The final version is saved to GitHub. Only then the exam drives are scored, once. The result is reported whatever it is.

**Main number.** Distance between guess and true position 1.0 s after the last sighting, for people who have left the front picture
(tracks with at least 4 sightings, person within 30 m, matched to one labelled person within 1.2 m on average). Median; 95 % range by resampling whole drives.

**Compared with**
- the last seen place
- "keeps walking straight on": a straight line through the sightings of the last second (at least 3)
- the memory of the film

**The memory passes the exam if**
1. it is closer than the last seen place, with the whole 95 % range of the difference below zero,
2. it is not worse than "straight on": the 95 % range of the difference stays below +0.10 m,
3. the person is inside the marked area in at least 90 % of cases.

**Always reported too:** 0.5, 1.5, 2 and 3 s; day and dark drives; standing and walking people; size of the marked area; people the system never remembered;
people deleted from memory who were within 2 m of the car afterwards; tracks that match no labelled person.

**Known limits before we start.** One dataset, two regions in California, 8 s per drive. Few cyclists. Labels are made by people and can be wrong by some centimetres.
People from one drive are not independent, and a few drives hold most of the people; that is why whole drives are resampled.

## Added before the exam (22 December 2026): the final memory
`memory3.py`, settings in the line `P3`. Chosen on the 53 practice drives. About 35 settings were compared; most gave nearly the same accuracy.
The main number still counts only people with at least 4 sightings. The new memory already remembers people after 2 sightings; those count in "remembered at all".
The exam is run once with `python exam.py exam ROOT`. The film's memory is scored on the same drives for comparison.

# Animals: the rules, written before anything was taught (26 December 2026)

**Idea (Dileep):** animals are the main and most important obstacle on dark country roads. The same yellow and red light
as for people, only when the animal can get in our way, and earlier than for people.

## Why earlier
A person walks to the road and one can see it coming. A deer stands still and then runs. In the study by Blackwell and
others (2014, PMC4198184) deer fled from an approaching vehicle with a median of 4.6 seconds left, and
whether a deer would cross in front of the car could not be told from its behaviour. So we do **not** guess from how the animal moves.

## When the light comes on
1. The animal is found in 2 of the last 3 pictures (a single picture is never enough).
2. It is ahead of the car, and it could reach our lane before we have passed: sideways distance from our path is
   at most 1.5 m + 8 m/s x (seconds until we are there), and never more than 20 m. (8 m/s and 20 m are my picks.)
3. Yellow from the first moment this is true, whatever yellow time the driver has set. Red as for people: from the driver's
   own red time, never later than the stopping time.
4. It stays on until the animal is behind us or can no longer reach us.

## The detector
A small extra program for the heat picture that knows one thing: "animal". The three programs for people stay exactly as they
are, so people cannot get worse.
- **Taught on:** outlines of real four-legged animals (COCO; camera traps from Missouri and ENA24) drawn warm into night heat
  pictures of drives that are not used in the exam, and real heat pictures of deer from drones (ThermalDroneDeer, training part).
  People and warm objects are drawn in the same way without being an answer, so that "something was drawn here" is no clue.
- **Never taught on:** the exam material below.

## Exam (each once, with the strength limit fixed before on other pictures)
1. **Real deer and wild boar from Poland** (87 heat pictures from eye height, MIT licence), set into the ten drives of the live
   program at 10 to 60 m. Drives and animals are both new to the detector.
2. **Real deer filmed from a moving car in Illinois** (72 sightings, another camera, looking sideways). Only measured, not used for teaching or
   published, because the recording has no licence.
3. **False calls:** the ten drives without any animal added, and 14 minutes of KAIST night driving.

**Passed if:** at least 90 % of the exam-1 animals at 10 to 30 m are found, at least half of the sightings of exam 2, and at most 1 false
steady light per 5 minutes in exam 3. Otherwise it does not go into the live program as switched on.

**Fixed before the exam (26 December, 22:30):** after two lessons the detector still took lane stripes and the warm arch under cars for animals. So a second small program takes a close look at every find.
Strength = root of (detector x close look), limit 0.75, chosen on five kept-back drives (61 s, no false light) and kept-back set-in animals.

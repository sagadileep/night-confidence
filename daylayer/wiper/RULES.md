# Virtual wiper: does the memory bridge the moment of wiping? Rules, written before any result (25 December 2026)

**Question:** a small wiper keeps the camera windows clear, but its blade crosses the picture. Does the system still know where the people are in that moment?

- **Drives:** 16 night drives with labelled people: 6 in snow (night exam) and the ten used before. Every picture counts (10 per second), people inside the thermal picture up to 60 m.
- **Wiper:** one sweep every 2 seconds. Two versions:
  - **Blade:** 0.4 s per sweep. A soft, out-of-focus bar, a quarter of the picture wide, crosses each picture. Black in the normal camera, in the thermal camera as warm as the average of the scene. The detectors run again on these pictures.
  - **Fully covered (harder than a real wiper):** both pictures completely blocked for 0.3 s.
- **Two ways to move:** both wipers together, or one second apart, so that one camera is always free. The radar is never blocked.
- The system knows when its own wiper moves. The memory then does not take "nothing seen" as "nobody there".
- **Frozen:** detectors, weights (a drive is never judged by weights that learned from it) and alarm limits as they are. The memory as in `joined/memory.py`.
- **Counted only in the pictures where a wiper moves:** share of labelled people the system knows (a) without a wiper, (b) with wiper and without memory, (c) with wiper and memory. Known means: an alarm, or for (c) also a remembered place, whose box overlaps the person by 0.3. Wiper start 0 s and 1 s, both counted.
- **Passed** if with the blade, both wipers together, (c) is at most 5 points below (a), with at most 5 more false boxes in 100 pictures. Everything is reported.
- **Not tested:** how well a real wiper cleans, streaks, vibration, and the gain from clean glass. The recorded drops stay in the pictures.

---
# Changed before any result was seen (25 December 2026, 19:01): Dileep's handover
The first run was stopped before it was looked at. New idea by Dileep: the wipers take turns, and while one eye is wiped the open eye becomes the main eye. This replaces the comparison above.

- **Version 1, together:** both wipers at the same moment, with memory. The bad example.
- **Version 2, taking turns:** one second apart, with memory, nothing else changed.
- **Version 3, handover:** taking turns, and where the blade covers a sensor, the system switches to weights in which this sensor does not count and the others count more. While the camera is wiped: thermal, radar, memory. While the thermal camera is wiped: normal camera, radar, memory. Afterwards back to normal.
- The handover weights and their alarm limits are **learned on the ten old drives** by covering one sensor there, never on the drive being judged, at 1 false alarm in 10 pictures. No hand tuning on results.
- Every version with the blade and with the harder "fully covered 0.3 s".
- **Passed** if version 3 with the blade is at most 3 points below "no wiper", not worse than version 2, and has at most 5 more false boxes in 100 pictures than "no wiper". "No compromise" may only be said if that holds.
- Also reported alone: the moments when the thermal camera is wiped, and the rain drives. These are the hard ones.

## First result, and one repair (25 December 2026)
First result (`results/wiper_first.json`): version 3 with the blade 78.3 % against 79.0 % without a wiper (allowed: 3 points less), version 2 also 78.3 %. False boxes 21.9 against 9.5 in 100 pictures. Allowed were 5 more. **Not passed.**

Cause: the memory showed all its remembered places in the whole picture, also places it had already lost before the wiper came, and places the blade does not hide.
**Repair, written before counting again:** a remembered place is shown only (1) where the blade covers the open view of the thermal camera or the main eye at this place, and (2) if the person was still seen in one of the last two pictures before the blade came there. Everything else unchanged. This was changed after seeing the first result on the same drives, so passing now is a repair, not an independent exam. False boxes are now also counted for the alarms alone.

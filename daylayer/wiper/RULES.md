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

# A zoomed camera look that knows people at night: small test. Rules, written before the count (30 December 2026)
**Why:** the zoomed look with a ready-made detector confirms only 19 % of the people the other sensors doubt ([result](RESULT_LIGHT_SPOT.md)). By eye about 13 of 43 failures (5 clear, 8 through glare) were visible to a human.
**Theory:** that is about 26 of the 85 unconfirmed moments, up to 5 points for the whole system. Above 3, so worth a small test.

**Correction first:** in the last test people were cut out by their label and false finds by the box of the sensors. Something that learns could use that difference. Now both are cut out by the box of the sensors. A person without any find cannot be confirmed and counts as missed. The ready-made zoomed look is counted again in the same way.

**Small test, no big training:**
- A ready-made picture reader (DINOv2 small, Apache 2.0) turns each cut-out into numbers. Only a simple line on top is taught: person or not.
- Lessons: night pictures of [BDD100K](https://huggingface.co/datasets/hirundo-io/bdd100k-val) (US dashcams; free for research, teaching and non-profit), people against places beside cars, at signs and lights, and random places; half of them with added glare, drops, blur and noise. Plus the Korean nights that are not being judged.
- The taught answer and the ready-made detector's answer are joined, with weights from the other nights. The yes/no limit lets 3 % of the other nights' false finds through.
- System rule as before: half of the allowed false finds for sure finds, half for doubtful ones the camera confirms.

**Marks:**
1. Doubtful people confirmed: at least 40 %, fooled at most 4 %.
2. Whole system, strict: at least 84, and the lower end of the 90 % range of the gain over the system without zoomed look (79.3) above 0.
Both reached: a proper training run is worth it. If not, the reason is looked for first and no big run is started.
**Weak points:** 27 people; drives used many times; the reasons for failure were seen before this test.

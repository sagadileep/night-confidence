# Heat leads, radar and laser help. Rules, written before the first count (30 December 2026)

**Question:** the heat camera finds, the other sensors weigh in on every doubtful find. Do we then find more people at the same number of false finds? And how often is each helper right? (Theory: [CONCEPT_LIGHT_CHECK.md](../CONCEPT_LIGHT_CHECK.md): one helper must be right 89 % of the time, two 81 %, three 76 %.)

**Data:** all 42 night drives of DSERT-RoLL that we have (10 old test drives, 32 of the night exam): dry, rain, snow, five nights. Every third picture is counted. People and cyclists up to 60 m inside the heat picture. These drives have been counted before, so this is development, not a final exam. 100 m is not tested here: the labels stop at 60 m.

**System:** finds of the two frozen heat detectors, with memory (past pictures only). Then the helpers are added one after the other: radar, laser, normal camera. All weights are learned on four nights and judged on the fifth, five times. No detector is taught.

**What the laser says about a find:** how far the thing in the box really is, its real height and width in metres, whether it stands free or belongs to something bigger, how deep it is, and how many laser points hit it compared with what a person would give there.

**Counted**
1. People found at 1 false find in 100 pictures (strict) and 1 in 10 (loose).
2. How often each helper alone is right on the doubtful finds: heat strength between the strict limit and 1 false find per picture. Share of people kept and of false finds rejected, mean of the two.
3. Chance range: the drives are drawn again 1,000 times.

**Marks**
- **Goal:** 90 of 100 people at the strict limit.
- **The laser earns its place** if heat + radar + laser finds at least 5 of 100 people more than heat + radar at the strict limit, and the lower end of the 90 % range is above 0.
- Everything is reported, also if it fails. One count. Repairs afterwards are named as repairs.

**The trap, and what we do about it**
The people were labelled with the help of the laser. Someone only the heat camera sees may have no label. Then the heat camera is punished and the laser is praised for the wrong reason. So:
- Every false find of any version above the loose limit is looked at in the heat and the normal picture **without** the laser and without knowing which version it came from. What is clearly a person is taken out of the false finds for all versions. Both results are reported, before and after.
- A person the laser does not hit has probably no label either. This cannot be repaired here and is said in the result.

## Added before the count
The laser measurement was set up only on the 565 labelled people, without looking at any false find. It reaches the right place for 90 %, median height 1.60 m (labels 1.80 m, the lowest 25 cm above the road are left out of the search). It hits 99 % of the labelled people: that is the trap described above, people it misses have no label.

---
# Second count: teach the system what the look-alikes are, in numbers (30 December 2026, written before the count)

**Why:** [fingerprints.json](fingerprints.json). One number alone already tells a person from each kind of look-alike in 88 to 99 of 100 comparisons (posts 88, warm spots 88, buildings 93, cars 94, trees 96, parked bikes 99), but it is a different number for each kind. The system so far knew only some of these numbers and could only draw one straight line through all of them.

**What it can bring at best** (the mistake is simply gone): the five known kinds 71 to 75 of 100 at the strict limit, all kinds 81; at the loose limit 82 to 84. So the 90 cannot be reached this way: 14 of 100 people are never proposed by the finder. More than 3 points are possible, so it is worth the count.

**What is new**
- Eleven heat numbers of every find (warmer than beside, evenly warm, head, warm from top to bottom, free on both sides and so on), next to laser, radar and normal camera.
- It is taught six kinds of things, not only person or not: person, car, post or tree or building, parked bike, warm spot. The kinds of the look-alikes come from looking at the pictures, 222 finds. All other finds without a label are taught as "something else".
- Two ways of weighing, one with lines, one with small decision trees. Their mean counts. Nothing is chosen afterwards.
- Finds that are, or perhaps are, people without a label are not used for teaching.

**Judged as before:** four nights teach, the fifth is judged. **Marks:** at least 3 points more than all four at the strict limit with the lower end of the 90 % range above 0, nothing lost at the loose limit. One count.
**Weak point:** I looked at these mistakes on all five nights before I chose the numbers, so a gain here has to be shown again on other recordings.

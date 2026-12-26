# Can this person get in our way? Rules, written before the exam (26 December 2026)

The light may only come on when there is something to worry about ([LIGHT.md](LIGHT.md)). Everybody else gets a small quiet mark.

**Data:** [PIE](https://github.com/aras62/PIE) (Rasouli et al., ICCV 2019, MIT licence): about 8 hours of city driving in Toronto, 1,842 people, for each one a box in every picture and a mark when he crosses the way of the car. Day drives, but only numbers are used, no pictures: how people walk near a car is what counts here. (Our own night drives have too few crossings: 5 in half of the data. That was tried first and thrown out.)

**From the numbers to places:** distance from the height of the box, the car's way from its speed and its turning sensor.

**What the program may know:** only the past. Where the person is beside our curve, how he walked in the last second, how many seconds until we are there, how far he would have to walk. **Not** the car's speed itself: the driver may already be braking for him, then the program would only learn from the driver. (Checked: without speed and distance it is just as good.)

**Two parts:** sets 01, 02 and 04 for learning and choosing (93 people in our way, 575 not). Sets 03, 05 and 06 are the exam, **one try**, untouched until now.

**Who counts:** people whom the car (faster than 2 m/s) would reach within 5.5 s.
- *In our way:* marked as crossing the car's way in at least 3 of these moments.
- *Not in our way:* never marked, and not listed as crossing.

**Counted:**
1. *In time:* light at least 2.5 s before we are there, or within half a second after he first counts.
2. *For nothing:* people not in our way for whom the light came on at all, and the share of pictures.

**Compared with the old rule:** light for everybody within 5.5 s.

**It is taken over if** in the exam (a) it is in time for at most 5 of 100 people fewer than the old rule, and (b) at most half as many people not in our way get the light.

On the learning part (each drive judged by a version that never saw it): in time 88 of 93 (old rule 90), for nothing 262 of 575 people (old 571), 14.5 % of the pictures (old 94.4 %).

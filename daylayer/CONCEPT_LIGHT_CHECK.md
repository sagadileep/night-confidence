# Heat leads, light settles the doubt (concept, 30 December 2026)

Dileep's order of the sensors:
1. **Heat camera, the backbone.** Finds what could be a person and how sure it is. Does the main work.
2. **Radar.** Adds distance and movement.
3. **Still in doubt: the headlight** points a small beam exactly there.
4. **The normal camera** looks at the lit place and says what it is.

If the doubt stays, the light spot stays on: then the driver can look for himself.

## Theory (rough, with our own assumptions, nothing tested)
- **Light at 100 m.** One main beam lamp may have at most [215,000 cd](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:42021X1720). That gives about 19 lux at 100 m, against about 0.1 lux above the edge of the low beam. Signal against noise in one picture point: light clothes about 13, dark clothes about 4. With 50,000 cd: 6 and 1.6. So light clothes are easy, dark clothes need nearly the full beam. (Clothes reflect 40 % or 5 %, lens f/1.6, 10 ms, 3 µm points.)
- **Time.** From a doubt at 120 m to the last braking point at 97 m the car needs 0.8 s at 100 km/h. Two heat pictures, aiming, three camera pictures and the computing need about 0.3 s.
- **What it can bring.** In the [stop-in-time test](stop_in_time/RESULT.md) 58 of 100 were sure enough and 95 were seen at all. If the light check confirms 87 % of the doubtful people, 90 of 100 are reached. It must also reject about 9 of 10 false finds. (Those numbers are approximate, see the correction there.)

## Laser, and all sensors weighed together (30 December, second step)
Dileep's idea: point a laser at the doubtful thing and see whether its size fits, or let all sensors balance the decision.

**What a laser gives at 100 m** (geometry only). Beam steps of 0.1 degrees put a point every 17 cm: about 29 points on a person seen from the front, 17 from the side, 86 on the back of a car, and less than one point across a 10 cm post. With 0.05 degrees: 115, 69 and 343 points. A [present sensor](https://www.mouser.com/datasheet/2/1099/Benewake_04_17_2024_AD2_S_X3-3441072.pdf) states 200 m on things that reflect 10 %. For very dark clothes (5 %) that is about 140 m by our estimate.

**What it can and cannot settle.** Of the 185 mistakes, 53 (29 %) sit on cars and 57 (31 %) beside or behind a real person. A car has a clearly different size. The hard part is the 68 (37 %) where nothing is labelled. In the heat picture, shape removed only 19 % of the mistakes. The laser measures real metres, which is more, but a bush of a person's size still fits.

**How good must the helpers be?** Simple model: the heat camera as measured (58 of 100 people at 1 false find in 100 pictures, 95 at 1 in 10), bell-shaped scores, helpers that judge independently of the heat camera. Goal 90 at 1 in 100:

| Helpers | Each must be right, own errors | Each must be right, errors partly shared (0.3) |
|---|---|---|
| 1 | 89 % | 89 % |
| 2 | 81 % | 84 % |
| 3 | 76 % | 81 % |

So three ordinary helpers do the work of one very good one. No sensor decides alone: each one adds or takes away points. Fixed yes/no limits are worse, they threw out 31 % of the real people in [our test](stop_in_time/MISTAKES.md).

**Order:** heat finds, radar and laser weigh in for every doubtful thing (invisible, no glare), the headlight spot and normal camera only if doubt stays.

**What exists:** steering a laser towards interesting places is known, by camera, by earlier tracks, or by its own weak finds ([overview in this paper](https://arxiv.org/pdf/2608.24282), [patent](https://patents.google.com/patent/US10281582B2/en)). Steering it by a heat camera's doubt was not found in one search. No proof that it is new.

**Counted since: [sensor_team/RESULT.md](sensor_team/RESULT.md).** The laser was right 80 % of the time, radar 63 %, the normal camera without extra light 50 %. The helpers share mistakes, so the table above is too friendly.

**How it was set up:** the Korean drives (DSERT-RoLL) hold heat, radar and laser together, labelled people up to 60 m. The laser was left out so far because the labels were made with it. That must be handled in the rules, or the laser looks too good.

## What exists already
- [LiDAS](https://doi.org/10.48550/arXiv.2512.08912) (Valeo, Mines Paris): headlights steered by the normal camera so that it sees better. No heat camera, no radar. Best gain at 20 to 60 m, about the same as normal lights beyond 70 m (read as an automatic summary).
- Mercedes and Audi light up a person who is already recognised. US patent 11117511: heat camera finds a person beyond the low beam, a second sensor finds the exact place, a marking light shines there.
- **Not found so far:** heat camera in doubt, then light, then the normal camera decides. Eight searches are no proof that it is new, and patents have not been checked properly.

## Open questions
Glare for the person and for oncoming cars; whether the law allows such a spot; people standing still (radar); dark clothes; rain and fog, where the beam lights up the air.

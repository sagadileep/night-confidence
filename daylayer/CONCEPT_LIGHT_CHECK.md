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

## What exists already
- [LiDAS](https://doi.org/10.48550/arXiv.2512.08912) (Valeo, Mines Paris): headlights steered by the normal camera so that it sees better. No heat camera, no radar. Best gain at 20 to 60 m, about the same as normal lights beyond 70 m (read as an automatic summary).
- Mercedes and Audi light up a person who is already recognised. US patent 11117511: heat camera finds a person beyond the low beam, a second sensor finds the exact place, a marking light shines there.
- **Not found so far:** heat camera in doubt, then light, then the normal camera decides. Eight searches are no proof that it is new, and patents have not been checked properly.

## Open questions
Glare for the person and for oncoming cars; whether the law allows such a spot; people standing still (radar); dark clothes; rain and fog, where the beam lights up the air.

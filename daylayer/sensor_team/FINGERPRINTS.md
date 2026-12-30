# What we look for and what gets in the way, in numbers (30 December 2026)

42 Korean night drives, all sensors, one ruler for everything. Middle value of each kind; the full ranges are in [fingerprints.json](fingerprints.json).

| | Person | Edge of a car | Post | Tree | Parked bike | Building |
|---|---|---|---|---|---|---|
| Looked at | 429 | 17 | 78 | 13 | 13 | 12 |
| Real height (m) | **1.65** | 1.63 | 1.62 | 7.7 | 1.05 | 9.9 |
| Real width (m) | **0.80** | 2.25 | 0.63 | 1.8 | 0.81 | 2.1 |
| Warmer than beside it (grey steps) | **48** | 16 | 6 | 3 | -5 | 29 |
| Warm from top to bottom (share) | **0.97** | 0.81 | 0.55 | 0.22 | 0.50 | 0.81 |
| Free on both sides (1 = fully) | **0.41** | -0.12 | 0.03 | -0.04 | -0.47 | 0.45 |
| Normal camera says "car" | **0** | 0.89 | 0 | 0 | 0 | 0 |
| **Best single number to tell them apart** | | on a car, 94 % | warmth, 88 % | height, 96 % | height, 99 % | height, 93 % |

89 more finds are warm spots nobody can name (head not warm, 88 %). Percent: how often this number alone puts a person and a look-alike in the right order (50 = luck).

**What this says:** a car's edge and a post are exactly as tall as a person. Height alone never settles it. Every look-alike has its own number that gives it away.

## Animals
Deer filmed from a car (1,508 deer, 948 moments, other heat camera): width / height 1.10 (0.73 to 1.53) against 0.47 (0.35 to 0.74) of a person; evenly warm 0.49 against 0.73; warm from top to bottom 0.91 against 0.97. A deer is about as wide as tall, a person half as wide.
Roe deer are 0.6 to 0.85 m tall at the shoulder and 0.95 to 1.35 m long, red deer 0.95 to 1.3 m tall ([Wikipedia](https://en.wikipedia.org/wiki/Roe_deer), [Animal Diversity Web](https://animaldiversity.org/accounts/Capreolus_capreolus/)). In size their double is the **parked bike** (1.05 m tall, 0.8 m wide). The bike is colder than its surroundings, the deer much warmer.
Not usable for shape: the films of wild boar, wolf, cow and bobcat, and the Japanese set. Their makers squeezed the pictures into squares.
No recording we have shows an animal together with laser and radar, so for animals the laser part is only calculated.

## Teaching these numbers: no gain
[Rules](RULES.md) before, one count. All numbers, six kinds of things, lines and decision trees: 69 of 100 at the strict limit, before 71 (range of the difference -4.8 to 0.0); loose 82, before 82. **Mark missed, not taken.** 17 false finds decide the strict limit and there are only 13 to 78 examples of each kind.

## What really holds us back
**1. I counted wrongly against us.** Looking at the "never found" people showed many who are perfectly visible. They walk in pairs and one find covers both, or the label sits a little beside the person. On the road the light would be there. Counted as "is there a find within 0.6 m of this person?" ([light.py](light.py), made after seeing this, so both ways are given):

| All four sensors | Strict | Loose |
|---|---|---|
| Found, old way | 71 | 82 |
| **Light at the person** | **75** | **87** |
| ... dry and rain nights | **84** | **94** |
| ... snow night | 61 | 76 |

By luck at an empty place: 0.2 %. With 0.43 m or 0.86 m instead of 0.6 m: 75 and 77 strict, 87 and 87 loose.

**2. Snow.** People there are fainter: jackets and snow hide the body, only legs and head glow. And at the same warmth the finder is worse in snow: with a hottest spot of 45 to 65 grey steps it finds 93 of 100 on other nights and 49 in snow (strict).

## Theory for the next teaching
If snow people were found as often as equally warm and equally tall people on other nights: **75 to 84 strict, 87 to 95 loose** over everything. That is at best 8 to 9 points, more than all look-alikes together (4 points, old way of counting). So the finder itself has to learn faint, half-hidden bodies, with the look-alikes and the animals in the same lesson.
**Limits:** one snow night with 10 people. The groups of equal warmth are small (15 to 113 moments).

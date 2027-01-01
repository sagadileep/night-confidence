# The far-people run: not passed (1 January 2027)
Rules, written before: [RULES.md](RULES.md). Strict limit, 100 km/h, in time in ... of 100 drives. Count: `count_six.py`; single detectors: `far.json`.

| | four (before) | six (with the two newly taught) | mark | |
|---|---|---|---|---|
| people on foot | 84 | 83 | at least 87 | failed |
| woman in winter | 55 | 57 | at least 65 | failed |
| man with a dog | 58 | 47 | at least 68 | failed |
| 8 night rides, mean | 93 | 85 | at least 91 | failed |
| weakest ride | 52 | 7 | at least 47 | failed |
| goal 90 on foot | | 83 | 90 | failed |

`four` stays the main version. The two new detectors are not taken into it.

**Alone:** `far1` 45 on foot and 55 on the rides (its start, `med1`: 71 and 82). `fars` 73 and 70 (its start, `all2`: 57 and 73).

**What probably went wrong:**
- The limits went up (`med1` 0.28 to `far1` 0.55; `all2` 0.44 to `fars` 0.58): the new ones find more that counts as false in the night traffic pictures. Small, faint things now look like people to them. Part of these may be real far people without a label; that is not known.
- On the rides they miss the cyclist close by: `fars` sees him at 20 to 60 m in only 30 to 42 % of single looks. Many small people in the lesson cost them the large cyclist.

**One thing worth keeping in mind (seen afterwards, no result):** `fars` with the larger input has 93 on foot alone (woman 99, dog 75) and still sees people at 150 to 180 m in 58 to 72 % of single looks, where `four` has 4 to 27 %. As a far look only, it may be useful. It is not good enough close by.

**The larger input without new teaching** (old, all2, med1 at 1,280 points): 94 on foot, all six recordings at least 77. The six recordings are known, so the night rides decide: [RULES_BIG_INPUT.md](RULES_BIG_INPUT.md). That exam has not run yet.

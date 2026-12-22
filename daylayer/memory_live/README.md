# The memory exam: does it work on drives it has never seen?

**Result: passed.** 50 sealed drives, opened once, on 22 December 2026. Rules and pass mark were saved before: [PROTOCOL.md](PROTOCOL.md).

![Result](../../docs/figures/memory_exam.png)

| 1 s after the front camera lost the person (105 people, 24 drives) | Typically off by | 95 % range |
|---|---|---|
| **Final memory** | **0.22 m** | 0.16 to 0.25 |
| "Keeps walking straight on" | 0.23 m | |
| Last seen place | 1.07 m | |

| Pass mark | Result |
|---|---|
| Closer than the last seen place | yes: 0.82 m closer (0.18 to 1.03) |
| Not worse than "straight on" by more than 0.10 m | yes: difference 0.00 m (-0.01 to +0.01) |
| At least 90 % inside the marked area | yes: 105 of 105, area about 4 m² |

The film version of the memory gives 0.27 m and an area of about 7 m² on the same drives (111 people).

## What it does not show
- **Hardly anything about the dark.** Only 3 of the 105 exam people were lost in the dark. On the practice drives it was 25, with the same accuracy (0.21 m), but those drives were used for tuning.
- **Many people are never remembered, mostly in the dark.** Of the people who left the picture within 25 m: exam 83 of 112 by day, 6 of 24 in the dark; practice 91 of 99 by day, 30 of 46 in the dark.
  The usual reasons are people in groups, and people the camera finds too late or not at all.
- **The guess itself is not smarter than walking straight on.** What the memory adds is a marked area that says how unsure it is, and a rule for when to forget.
- **People who stand still:** keeping the last place is slightly better (0.15 m against 0.22 m).
- **Real danger was rare.** One person came within 2 m of the car after being lost, and was still remembered. Nobody was deleted too early, but one case proves little.
- About a quarter of the tracks (106 of 430) match no single labelled person: wrong finds, mixed-up neighbours, or people without a label.
- One dataset, California, 8 seconds per drive, distances from a laser scanner.

Files: `memlive.py` (finding people, scoring), `memory3.py` (final memory), `exam.py` (scoring), `memlive_colab.ipynb` (GPU run), `results/memlive1` (all finds and numbers).

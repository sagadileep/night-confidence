# One eye is wiped, the other takes over (25 December 2026)

**Idea by Saga Dileep Sai:** small wipers keep the camera windows clear. They never move at the same time. While one camera is wiped, the open sensors become the main eye, then everything goes back to normal. Film: [Night_Confidence_Wiper.mp4](../../Night_Confidence_Wiper.mp4) · Rules and every change: [RULES.md](RULES.md) · The shield itself: [CAMERA_SHIELD.md](../../docs/CAMERA_SHIELD.md)

A virtual wiper was drawn into 16 real night drives (snow, rain, dry). One sweep of 0.4 s every 2 s per camera. Counted only in the pictures where a wiper moves.

| People the system knows | Blade | Harder: completely covered for 0.3 s | False boxes per 100 pictures (blade) |
|---|---|---|---|
| No wiper | 79 % | 79 % | 9.5 |
| Both wiped at the same time | 74 % | 62 % | 9.3 |
| Taking turns | 77 % | 74 % | 9.9 |
| **Taking turns, with handover** | **77 %** | **75 %** | **9.6** |

- **It costs about 2 points while a wiper moves**, range 1 to 4 by drawing the drives again. Nearly no compromise, but not none.
- **Taking turns brings the most.** The memory helps when a camera is completely covered: with both covered, from 57 to 62 %, in rain from 30 to 63 %.
- **The handover alone brings little with a blade** (76.8 against 76.7 %), because the blade covers only a quarter of the picture. It helps when the thermal camera is completely covered: 74 against 70 %. When the normal camera is covered it is slightly worse than doing nothing (76 against 78 %).
- **Hardest moment:** thermal camera wiped in the rain. Blade 73 % (without wiper 79 %), completely covered 65 % (77 %). Only 56 and 43 labelled moments.

## Not passed at first
The first count failed our rule: 21.9 false boxes in 100 pictures, 9.5 without a wiper. The memory showed old places all over the picture. It now shows only people who were seen until the blade came. This was changed after seeing the first result on the same drives, so the table is not an independent exam. First result: `results/wiper_first.json`.

## Not tested
No real wiper was built. Streaks, vibration, wear and the gain from clean glass are not simulated; the recorded drops stay in the pictures.

## Next
Use the handover only when the thermal camera is wiped, where it helps, and test that on new drives.

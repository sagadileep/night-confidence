# The far run: small animals far away, on new roads (29 December 2026, written before it starts)

**Why:** above 60 km/h the light comes too late. Looked at first where the metres are lost. Clearly visible animals get their light at 40 to 66 m, 2 m after the detector sees them first. Late are the small ones: boar, dogs and sheep are 5 to 8 points tall in the picture at 50 m.

**Starting point** (`far.py`, 50 real animals from kept-back places at each distance, on kept-back roads, one picture, strength 0.18):

| Distance | 20 m | 30 m | 40 m | 50 m | 60 m | 75 m | 90 m |
|---|---|---|---|---|---|---|---|
| Found | 82 % | 70 % | 63 % | 72 % | 50 % | 45 % | 34 % |

Wrong finds on the empty roads: 2.5 in 100 pictures. Looking a second time at the middle of the picture, twice as large, helps little so far (50 m: 78 %), but the detector never learned that view.

**What is new in the teaching** (`mix.py`, `FARRUN`)
- 7,389 pictures of new roads (`far_run/road_prep.py`): RWTH Aachen roadside set (17 places, 9 of 107 films left out because they are damaged) and 600 of R-LiViT. RIFIR is not used, its pictures are nearly black.
- On the new roads an animal gets the size that fits there. The size comes from the cars and people in the pictures of that place.
- Almost half of the set-in animals are 5 to 13 points tall.
- An animal is only taught if it can be told from what is around it and nothing covers it. Before, some boxes stood on animals nobody could see.
- Fewer animals from drawn outlines (12 instead of 40 %), one of them looked like an arrow on the road.
- A quarter of the pictures is the middle, twice as large.
- Every find of the present detector on the new roads was looked at by eye (728 pictures, down to strength 0.12), so that no real animal is taught as empty road. There were real dogs on a lead in 13 pictures at two places. These and all doubtful ones (33 pictures together) are left out. The other finds are wrong ones: lamps, wheels, worn spots in the road, leaves. They are now shown more often.

6,000 small steps (2e-4) from the paint run.

**How it is chosen:** snapshot, strength and second view only with `far.py`, `fair.py` and the watch evening of the car deer.

**Marks. It replaces the present version if**
1. `far.py`: at 40 to 75 m together clearly more found than now (now 58 %, needed at least **67 %**), with no more wrong finds on empty roads,
2. set-in animals in the ten drives not worse than now: 53 / 52 (`SEED=66`) and 55 / 54 (`SEED=99`), and in the drives above 45 km/h the middle light at least **8 m earlier** (now 30 m),
3. at most 2 false lights in the ten drives and at most 3 in KAIST,
4. real deer from the car at least 93 % (now 95 %) and films at least 56 % (now 58 %),
5. **new exam, never seen by any version:** the 800 pictures of `xt_B2` (other places: town, motorway, country roads, day, night, rain, fog). Not more wrong finds than the present version.

**Also looked at, without a mark:** the nine pictures with the large dog on the wet street (`xTB1/loc6`), real and not taught. The present version finds it in 7 of them above 0.18 (`far_run/drop4.json` keeps them out of the teaching).

## Result (29 December 2026, 17:15): not passed, the present version stays

The run went through on Colab (T4, 72 minutes). It failed the first mark on the material for choosing, so the exams were not opened for it.

| 40 to 75 m, 179 animals, one picture | Found | Wrong finds in 100 empty pictures |
|---|---|---|
| Present version, strength 0.18 | 58 % | 2.5 |
| After the far run, 0.18 | 63 % | 5.8 |
| ... with the middle twice as large | 69 % | 6.6 |
| ... as strict as the present version (2.5 wrong) | 53 % | 2.5 |
| 35 % new and 65 % old network mixed, 0.18 | 60 % | 2.6 |
| Needed | 67 % | not more than 2.5 |

- It did not learn to see better, it only became less strict. Close up it even got worse (20 and 30 m, as strict as now: 75 to 64 %).
- **The limit is the picture.** 28 % of these animals cannot be told from what is around them at all: 4 to 9 points tall, on a car, on a kerb, in the noise. Of the ones that can be told, the present version already finds 73 %.
- The mixed network is a little better (+3 points as strict as now, range 1 to 6, picked from two mixes on the same pictures, so rather less in truth). Too little to replace anything.
- New roads, two of the four exam places (400 pictures): present version wrong finds in 39, after the run 52. Nearly all are one and the same house corner. The other two places stay closed.
- **A mistake on the way:** the start file was a half precision copy, and 4 of its values were over the limit of that format. So 4 channels were silent in the whole run, and the saved files had broken numbers. They were mended to exactly the network that was taught. The present version with the same 4 channels silent does practically the same (57 % at 40 to 75 m), so this did not decide the result. `teach2.py` now refuses such a file and saves these values in full.


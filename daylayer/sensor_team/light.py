"""Second way of counting: is there a light at this person? A find counts for a labelled person if its middle is at most 0.35 of his height beside him (0.6 m), it overlaps at least half in height and is of similar height. One find may count for two people side by side. False finds stay as before.
Exec'd after team.py: needs TM, A, Q (people without label)."""
import numpy as np
def lit_count(R_, reach=.35):
    g, f, n = TM.count(R_, A, Q); o = []
    for s, dist, st, oid, key in g:
        a = A[s][int(key.rsplit('/', 1)[1])]; j = [str(x) for x in a['obj_ids']].index(oid); b = a['gt_boxes_thermal'][j]; u, h = b[0] + b[2] / 2, b[3]; best = st
        for x in R_[key]:
            U = (x[2] + x[4]) / 2; ov = min(x[5], b[1] + h) - max(x[3], b[1]); H = x[5] - x[3]
            if (abs(U - u) < reach * h or x[2] <= u <= x[4]) and ov > .5 * min(h, H) and .5 < H / h < 2: best = max(best, x[0])
        o.append((s, dist, best, oid, key))
    return o, f, n

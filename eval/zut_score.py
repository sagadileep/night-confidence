"""Score eval/zut_run.py on real German night drives (ZUT FIR ADAS): single frames, and the steady rule.

Targets: Pedestrian, Cyclist, Motorcyclist, Scooterist (classes 0, 3, 4, 5): all are people the HUD must frame.
Ignored (neither found nor false alarm): Occluded, Body-parts, Unknown, Baby carriage, Pets (1, 2, 6, 7, 8).
A detection finds a target at IoU >= 0.3 (frames are 320x240, so boxes are tiny).
Labelled frames come every 10th camera frame (about 3 per second), so the steady rule is
"seen in 2 of the last 3 frames" (one second), the 3-of-5-at-15-fps rule from eval/RANGE.md stretched to this rate.

Per frame: share of targets found, false alarms per frame.
Over time: targets are linked from frame to frame (same person: IoU >= 0.2 with their box in the previous frame),
false-alarm boxes likewise. A person is warned when the steady rule fires on their track; a false warning is a
false-alarm track on which the steady rule fires.

usage: python eval/zut_score.py "label" zut.json threshold ["label" zut.json threshold ...] [--json out.json]
"""
import json, sys
import numpy as np

TARGET, IGNORE = {0, 3, 4, 5}, {1, 2, 6, 7, 8}
FPS_CAM = 30.0


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)


def link(prev, cur, thr=0.2):
    """greedy: index in prev for each box in cur, or -1"""
    out, used = [-1] * len(cur), set()
    pairs = sorted(((iou(p, c), i, j) for i, p in enumerate(prev) for j, c in enumerate(cur)), reverse=True)
    for v, i, j in pairs:
        if v < thr: break
        if i in used or out[j] >= 0: continue
        used.add(i); out[j] = i
    return out


def frame_match(fr, thr):
    tg = [g[1:] for g in fr['gt'] if g[0] in TARGET]
    ig = [g[1:] for g in fr['gt'] if g[0] in IGNORE]
    found = [False] * len(tg); fa = []
    for p, *b in sorted(fr['det'], key=lambda d: -d[0]):
        if p < thr: continue
        best, bj = 0.3, -1
        for j, g in enumerate(tg):
            if not found[j] and iou(b, g) >= best: best, bj = iou(b, g), j
        if bj >= 0: found[bj] = True
        elif not any(iou(b, g) >= 0.3 or (b[0] >= g[0]-2 and b[2] <= g[2]+2 and b[1] >= g[1]-2 and b[3] <= g[3]+2) for g in ig + tg):
            fa.append(b)
    return tg, found, fa


def tracks(frames, boxes_per_frame, hits_per_frame):
    """link boxes across consecutive labelled frames; return list of tracks: [(frame_i, hit), ...]"""
    out, prev, prev_ids = [], [], []
    for fi, (boxes, hits) in enumerate(zip(boxes_per_frame, hits_per_frame)):
        gap = fi > 0 and frames[fi]['frame'] - frames[fi-1]['frame'] > 15   # a jump in the recording: start over
        lk = [-1] * len(boxes) if gap else link(prev, boxes)
        ids = []
        for j, b in enumerate(boxes):
            if lk[j] >= 0: tid = prev_ids[lk[j]]
            else: tid = len(out); out.append([])
            out[tid].append((fi, hits[j])); ids.append(tid)
        prev, prev_ids = boxes, ids
    return out


def steady(track, k=2, n=3):
    seq = [h for _, h in track]
    for i in range(len(seq)):
        if sum(seq[max(0, i-n+1):i+1]) >= k:
            return i
    return None


if __name__ == '__main__':
    args = sys.argv[1:]
    jo = None
    if '--json' in args:
        i = args.index('--json'); jo = args[i+1]; del args[i:i+2]
    res = {}
    for lab, path, thr in zip(args[::3], args[1::3], args[2::3]):
        thr = float(thr); data = json.load(open(path))
        n_t = n_f = 0; nfa = 0; frames_total = 0; minutes = 0.0
        speed_bins = {'< 50 km/h': [0, 0], '50-80 km/h': [0, 0], '80+ km/h': [0, 0]}
        size_bins = {'< 15 px': [0, 0], '15-30 px': [0, 0], '30+ px': [0, 0]}
        warned = total_tracks = 0; leads = []; false_warn = 0; fa_list = []
        for drive, frames in data.items():
            frames_total += len(frames)
            minutes += (frames[-1]['frame'] - frames[0]['frame']) / FPS_CAM / 60
            tboxes, thits, fboxes = [], [], []
            for fr in frames:
                tg, found, fa = frame_match(fr, thr)
                n_t += len(tg); n_f += sum(found); nfa += len(fa)
                sp = fr['speed'] or 0
                sb = '< 50 km/h' if sp < 50 else ('50-80 km/h' if sp < 80 else '80+ km/h')
                for g, f in zip(tg, found):
                    h = g[3] - g[1]
                    zb = '< 15 px' if h < 15 else ('15-30 px' if h < 30 else '30+ px')
                    speed_bins[sb][0] += 1; speed_bins[sb][1] += f
                    size_bins[zb][0] += 1; size_bins[zb][1] += f
                tboxes.append(tg); thits.append(found); fboxes.append(fa)
            for tr in tracks(frames, tboxes, thits):
                if len(tr) < 3: continue        # people seen in fewer than 3 labelled frames (< 1 s) are not counted
                total_tracks += 1
                s = steady(tr)
                if s is not None:
                    warned += 1
                    leads.append((frames[tr[s][0]]['frame'] - frames[tr[0][0]]['frame']) / FPS_CAM)
            for tr in tracks(frames, fboxes, [[True] * len(b) for b in fboxes]):
                s = steady(tr)
                if s is not None:
                    false_warn += 1
                    fi = tr[s][0]
                    fa_list.append(dict(drive=drive, frame=frames[fi]['frame'], boxes=fboxes[fi]))
        r = dict(threshold=thr, frames=frames_total, minutes=round(minutes, 1), targets=n_t,
                 found_single_frame=n_f / max(n_t, 1), false_alarms_per_frame=nfa / frames_total,
                 by_speed={k: dict(n=v[0], found=v[1] / v[0] if v[0] else None) for k, v in speed_bins.items()},
                 by_size={k: dict(n=v[0], found=v[1] / v[0] if v[0] else None) for k, v in size_bins.items()},
                 people_tracks=total_tracks, warned_steady=warned / max(total_tracks, 1),
                 seconds_from_first_visible_to_steady_warning_median=float(np.median(leads)) if leads else None,
                 warned_within_1s=float(np.mean(np.array(leads) <= 1.0)) if leads else None,
                 false_steady_warnings=false_warn, false_steady_warnings_per_10min=false_warn / max(minutes, 1e-9) * 10)
        r['false_warning_examples'] = fa_list
        res[lab] = r
        print(f"{lab} (threshold {thr}): {frames_total} frames, {minutes:.1f} min of driving, {n_t} people in frames")
        print(f"   single frame: {r['found_single_frame']*100:.0f}% found, {r['false_alarms_per_frame']:.3f} false alarms per frame")
        for k, v in r['by_speed'].items(): print(f"   {k:11s} n={v['n']:5d}  found {v['found']*100 if v['found'] is not None else float('nan'):.0f}%")
        for k, v in r['by_size'].items(): print(f"   {k:11s} n={v['n']:5d}  found {v['found']*100 if v['found'] is not None else float('nan'):.0f}%")
        print(f"   steady rule: {warned}/{total_tracks} people warned ({r['warned_steady']*100:.0f}%), "
              f"median {r['seconds_from_first_visible_to_steady_warning_median']:.2f} s after first visible, {r['warned_within_1s']*100:.0f}% within 1 s")
        print(f"   false steady warnings: {false_warn} ({r['false_steady_warnings_per_10min']:.1f} per 10 min)")
    if jo: json.dump(res, open(jo, 'w'), indent=1)

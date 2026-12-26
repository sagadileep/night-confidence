"""Night Confidence: does the eye cue help? A short test for one driver. Rules: RULES_EYE_TEST.md. usage: python eye_test.py [folder]"""
import sys, os, json, glob, time, random, itertools, datetime, numpy as np, cv2
import live
from live import T, width, W_, G_, OK, RED, YE, BG
HOME = live.HOME; DIR = os.path.join(HOME, 'eye_test'); now = time.perf_counter; WIN = 'Night Confidence eye test'
VW, VH, VX = 1440, 760, 80; live.CW, live.CH, live.CX, live.CY = VW, VH, VX, 0; live.my.update(yellow=5.5, red=2.75, light=1., clear=True); DISPLAY = [800., 830.]


def key(ms=4): k = cv2.waitKey(ms); return k & 255 if k >= 0 else 255
def page(L, wait=(32,), small=None):
    im = np.full((900, 1600, 3), BG, np.uint8); y = 450 - 26 * len(L)
    for i, t in enumerate(L): T(im, 800, y + 52 * i, t, 32 if i == 0 else 21, W_ if i == 0 else (205, 205, 205), 600 if i == 0 else 400, 'c')
    if small: T(im, 800, 860, small, 16, G_, 400, 'c')
    k = 255
    while k not in wait:
        cv2.imshow(WIN, im); k = key(20)
        if k == 27: raise KeyboardInterrupt
    return k


def plan(M, rnd, tries=0):
    """every piece with people twice, with and without the cue, one of them mirrored. Rounds 2, 4, ... swap the cue"""
    g = random.Random(100 + rnd // 2 + 1000 * tries); E = [m['id'] for m in M if m['kind'] == 'person']; Q = [m['id'] for m in M if m['kind'] == 'quiet']; g.shuffle(E); g.shuffle(Q); n = len(E); swap = rnd % 2; A, B = [], []
    for i, e in enumerate(E): c = bool((i + swap) % 2); m = bool((i // 2) % 2); A.append((e, c, m)); B.append((e, not c, not m))
    for i, q in enumerate(Q): (A if i % 2 else B).append((q, bool((i // 2 + swap) % 2), bool(i % 3 == 0)))
    g.shuffle(A); g.shuffle(B)
    while [q[0] for q in B[:4]] and set(q[0] for q in B[:4]) & set(q[0] for q in A[-4:]): g.shuffle(B)      # never the same piece shortly after itself
    return A + B


def clip(m, cue, mirror, look, seven, digits=True):
    """plays one piece. Returns presses and looks, times counted from its first picture"""
    F = [cv2.imread(os.path.join(DIR, m['id'], f'{k:03d}.jpg')) for k in range(m['n'])]; F = [cv2.flip(f, 1) for f in F] if mirror else F; D = [[dict(d, x=VW - d['x'] if mirror else d['x'], out=-d['out'] if mirror else d['out']) for d in q] for q in m['dangers']]
    calm = live.Calm(); calm.err = look.err if look else 0.; live.my['cue'] = cue; t = m['t']; end = t[-1] + .1; g = random.Random(seven * 97 + m['n']); slots = int(end / .8); S = [g.choice([1, 2, 3, 4, 5, 6, 8, 9]) for _ in range(slots)]
    for i in g.sample(range(slots), min(seven, slots)): S[i] = 7
    base = np.full((900, 1600, 3), BG, np.uint8); cv2.rectangle(base, (690, 772), (910, 890), (44, 36, 33), -1); T(base, 670, 842, 'count the 7s' if digits else '', 24, W_, 500, 'r'); T(base, 930, 842, 'Person?  Press SPACE', 24, W_, 600); P, pressed, late = [], False, []; last = None; t0 = now() + .05; called = None; away = lost = 0
    while True:
        s = now() - t0
        if s >= end: break
        k = max(int(np.searchsorted(t, s, 'right')) - 1, 0); z = min(int(max(s, 0) / .8), slots - 1); ok = bool(P) and s - P[-1] < .8      # shows him that his key was taken
        if (k, z, ok) != last:
            if last is None or k != last[0]:
                m_ = F[k].copy(); q = D[max(k - 1, 0)] if k else []; xy = look.xy if look else None; calm.lost = look is not None and xy is None; calm.xy = xy or DISPLAY; q = [dict(d) for d in q]; 
                if pressed: [p.update(seen=float(t[k])) for p in calm.P.values()]; pressed = False      # he pressed: he knows, the cue is silent
                best = calm.step(t[k], k, q); lost += xy is None; away += xy is not None and xy[1] > 772
                if best is not None and cue and called is None: called = round(float(t[k]), 2)
                calm.draw(m_, q); base[0:VH, VX:VX + VW] = m_
            im = base.copy(); T(im, 800, 858, str(S[z]) if digits else '', 80, W_, 700, 'c')
            if ok: cv2.rectangle(im, (920, 806), (1230, 856), OK, -1); T(im, 1075, 840, 'SPACE  noticed', 24, (24, 20, 20), 600, 'c')
            cv2.imshow(WIN, im); late.append(now() - t0 - t[k]) if last is None or k != last[0] else None; last = (k, z, ok)
        c = key(2)
        if c == 27: raise KeyboardInterrupt
        if c == 32 and (not P or now() - t0 - P[-1] > .3): P.append(round(now() - t0, 3)); pressed = True
    if not digits: return dict(press=P)
    im = np.full((900, 1600, 3), BG, np.uint8); T(im, 800, 430, 'How many 7s?', 32, W_, 600, 'c'); T(im, 800, 490, 'press 0  1  2  3  4', 21, G_, 400, 'c'); a = 255
    while a not in [ord(c) for c in '01234']:
        cv2.imshow(WIN, im); a = key(10)
        if a == 27: raise KeyboardInterrupt
    return dict(press=P, answer=a - 48, sevens=S.count(7), called=called, looks=calm.log, late_ms=round(float(np.median(late)) * 1000, 1), eyes_on_display=round(away / m['n'], 2), eyes_lost=round(lost / m['n'], 2))


def count(R, M):
    """the numbers of the rules, nothing else"""
    M = {m['id']: m for m in M}; V = {}; o = {}
    for i, r in enumerate(R):
        m = M[r['id']]; f = m['first'] if m['kind'] == 'person' else 1e9; hit = next((p for p in r['press'] if p >= f), None); r['nothing'] = sum(p < f for p in r['press']); r['missed'] = m['kind'] == 'person' and hit is None
        if m['kind'] == 'person': r['took'] = round((hit if hit is not None else m['t'][-1] + .1) - f, 2); r['showing'] = 1 + sum(q['id'] == r['id'] for q in R[:i]); V.setdefault(r['id'], {})[r['cue']] = r
    pair = {i: round(v[False]['took'] - v[True]['took'], 2) for i, v in V.items() if len(v) == 2}; x = np.array(list(pair.values()))
    if len(x): h = abs(x.mean()); o['chance'] = round(float(np.mean([abs((x * s).mean()) >= h - 1e-9 for s in itertools.product((1, -1), repeat=len(x))])), 3); o['earlier_with_cue_s'] = round(float(x.mean()), 2); o['middle_s'] = round(float(np.median(x)), 2)
    md = lambda q: round(float(np.median(q)), 2) if len(q) else None; P = [r for r in R if 'took' in r]
    for c, n in ((True, 'with'), (False, 'without')): a = [r for r in P if r['cue'] == c]; o[n] = dict(pieces=len(a), took=md([r['took'] for r in a]), missed=sum(r['missed'] for r in a), nothing=sum(r['nothing'] for r in R if r['cue'] == c), first_showing=md([r['took'] for r in a if r['showing'] == 1]), sevens_wrong=sum(r['answer'] != r['sevens'] for r in R if r['cue'] == c))
    o['pairs'] = pair; new = [v for i, v in pair.items() if M[i]['new']]; o['new_only_s'] = md(new); b = o.get('earlier_with_cue_s', 0); sure = o.get('chance', 1) <= .05 and len(pair) == sum(m['kind'] == 'person' for m in M.values()); o['verdict'] = 'helps' if sure and b > 0 and o['with']['nothing'] <= o['without']['nothing'] else 'hurts' if sure and b < 0 else 'not decided'; return o


def unpack():
    import tarfile, io; P = sorted(glob.glob(os.path.join(HOME, 'pieces', 'eye_test.tar.*'))); f = os.path.join(DIR, 'complete.txt')
    if not os.path.exists(f): print('Unpacking the test, only the first time ...', flush=True); tarfile.open(fileobj=io.BytesIO(b''.join(open(p, 'rb').read() for p in P))).extractall(HOME, filter='data'); open(f, 'w').write('ok')


def main():
    unpack(); M = json.load(open(os.path.join(DIR, 'pieces.json'))); os.makedirs(os.path.join(HOME, 'log'), exist_ok=True); old = [json.load(open(f)) for f in glob.glob(os.path.join(HOME, 'log', 'eye_test_*_done.json'))]; tries = len(old); rnd = sum(any(p['press'] for p in q['pieces']) for q in old); R = []; by = {m['id']: m for m in M}
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1600, 900); look = live.webcam(WIN); cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN); whole = False
    save = lambda: json.dump(dict(round=rnd + 1, when=datetime.datetime.now().isoformat(timespec='minutes'), eyes='webcam' if look else 'none', eyes_error_px=look.err if look else None, result=count(R, M) if R else None, pieces=R), open(os.path.join(HOME, 'log', f'eye_test_{tries + 1:02d}_{"done" if whole else "stopped"}.json'), 'w'), default=float)
    try:
        p = next(m for m in M if m['kind'] == 'practice'); page(['Step 1: press SPACE when you see a person', 'You see a night drive. Somewhere a person or a rider appears.', 'As soon as you notice somebody: press SPACE, the long key.', 'Try it now.   SPACE  start'], small='ESC stops at any time.')
        while not any(x >= p['first'] for x in clip(p, False, False, look, 0, False)['press']): page(['You did not press SPACE', 'A person was standing on the right side of the road.', 'Press SPACE as soon as you see him.   SPACE  once more'])
        page(['Very good. Step 2: also count the 7s', 'Below the road a digit keeps changing. Count how often a 7 appears.', 'And still: SPACE as soon as you notice a person.', 'Sometimes a soft light calls you, sometimes not. Sometimes nobody is there.', 'Try both together.   SPACE  start'], small='' if look else 'Without a webcam the system does not know your eyes. The cue stays until you press SPACE.')
        while True:
            q = clip(p, True, True, look, 2)
            if q['press']: break
            page(['The person was missing', 'Counting is only the second job. The first one: SPACE as soon as you see a person.', 'SPACE  once more'])
        page(['Good', f"There were {q['sevens']} sevens, you said {q['answer']}." + ('' if q['answer'] == q['sevens'] else ' No problem, people matter more.'), 'SPACE  go on']); L = plan(M, rnd, tries - rnd); page(['Ready?', f'{len(L)} short pieces, about five minutes. There is a pause in the middle.', 'SPACE  start']); g = random.Random(rnd * 7 + 1)
        for i, (n, c, mi) in enumerate(L):
            if i == (len(L) + 1) // 2: page(['Half is done', 'Rest your eyes for a moment.', 'SPACE  go on'])
            im = np.full((900, 1600, 3), BG, np.uint8); T(im, 800, 450, f'{i + 1} of {len(L)}', 24, G_, 500, 'c'); cv2.imshow(WIN, im); t = now()
            while now() - t < .9: key(10)
            R.append(dict(id=n, cue=c, mirror=mi, **clip(by[n], c, mi, look, g.randint(0, 3)))); save()
        whole = True; save(); os.remove(os.path.join(HOME, 'log', f'eye_test_{tries + 1:02d}_stopped.json')); o = count(R, M); a, b = o['with'], o['without']; w = {'helps': 'The cue helped you in this round.', 'hurts': 'The cue slowed you down in this round.', 'not decided': 'Not decided yet in this round.'}[o['verdict']]
        page([w, f"You noticed people after {a['took']:.1f} s with the cue and {b['took']:.1f} s without.", f"Missed: {a['missed']} with, {b['missed']} without.   Pressed for nothing: {a['nothing']} with, {b['nothing']} without.", 'SPACE  end'], small='One driver, few pieces: a first sign, no proof.' if any(q['press'] for q in R) else 'You never pressed SPACE, so this round does not count.')
    except KeyboardInterrupt: print('Stopped. What you did so far is saved.')
    if look: look.close()
    cv2.destroyAllWindows(); print('End. Write "done" to Claude.')


if __name__ == '__main__': main()

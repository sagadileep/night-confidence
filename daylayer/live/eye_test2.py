"""Night Confidence, second eye test: eyes only, clear view, clear view with cue. Rules: RULES_EYE_TEST2.md. usage: python eye_test2.py [folder]"""
import sys, os, json, glob, time, itertools, datetime, io, tarfile, numpy as np, cv2
import live
from live import T, W_, G_, OK, BG
HOME = live.HOME; now = time.perf_counter; WIN = 'Night Confidence eye test 2'; VW, VH, VX = 950, 760, 325; Z = VW / 640; live.CW, live.CH, live.CX, live.CY = VW, VH, VX, 0; live.my.update(yellow=5.5, red=2.75, cue=True); LOOK = [800., 830.]; DIGIT = 1.5; END = 3.5


def key(ms=4): k = cv2.waitKey(ms); return k & 255 if k >= 0 else 255
def page(L, wait=(32,), small=None):
    im = np.full((900, 1600, 3), BG, np.uint8); y = 450 - 26 * len(L)
    for i, t in enumerate(L): T(im, 800, y + 52 * i, t, 32 if i == 0 else 22, W_ if i == 0 else (205, 205, 205), 600 if i == 0 else 400, 'c')
    if small: T(im, 800, 860, small, 16, G_, 400, 'c')
    k = 255
    while k not in wait:
        cv2.imshow(WIN, im); k = key(20)
        if k == 27: raise KeyboardInterrupt
    return k


def scene(D, m, ask=True):
    F = [cv2.resize(cv2.imread(os.path.join(D, m['id'], f'{k:03d}.jpg')), (VW, VH), interpolation=cv2.INTER_CUBIC) for k in range(m['n'])]; calm = live.Calm(); base = np.full((900, 1600, 3), BG, np.uint8); cv2.rectangle(base, (740, 776), (860, 886), (44, 36, 33), -1); T(base, 720, 842, 'read the digit' if ask else '', 22, G_, 400, 'r'); T(base, 880, 842, 'Person?  Press SPACE', 24, W_, 600)
    im = base.copy(); T(im, 800, 450, '+', 40, G_, 400, 'c'); cv2.imshow(WIN, im); t = now()
    while now() - t < .7:
        if key(5) == 27: raise KeyboardInterrupt
    P, last, late, t0 = [], None, [], now() + .02
    while True:
        s = now() - t0
        if s >= min(END, m['n'] * .1) or (P and P[-1] > .25 and s > P[-1] + .6): break
        k = min(max(int(s * 10), 0), m['n'] - 1); dig = s < DIGIT; ok = bool(P) and s - P[-1] < .6
        if (k, dig, ok) != last:
            if last is None or k != last[0]:
                v = F[k].copy()
                if m['cond'] == 'C': q = [dict(d, x=d['x'] * Z, y=d['y'] * Z, r=d['r'] * Z, out=0, sec=2. if d['r'] >= 55 else 4.) for d in m['dangers'][k]]; calm.xy = list(LOOK); calm.step(k * .1, k, q); calm.draw(v, q)
                base[0:VH, VX:VX + VW] = v; late.append(s - k * .1)
            im = base.copy()
            if dig and ask: T(im, 800, 848, str(m['digit']), 44, W_, 700, 'c')
            if ok: cv2.rectangle(im, (872, 806), (1182, 856), OK, -1); T(im, 1027, 840, 'SPACE  noticed', 24, (24, 20, 20), 600, 'c')
            cv2.imshow(WIN, im); last = (k, dig, ok)
        c = key(2)
        if c == 27: raise KeyboardInterrupt
        if c == 32 and (not P or s - P[-1] > .3): P.append(round(now() - t0, 3))
    a = page(['Which digit was it?', 'press 1 to 9,  0 if you do not know'], [ord(c) for c in '0123456789']) - 48 if ask else None
    return dict(press=P, answer=a, late_ms=round(float(np.median(late)) * 1000, 1))


def count(R):
    """the numbers of the rules, nothing else"""
    for r in R: h = next((p for p in r['press'] if p > .25), None); r['noticed'] = h is not None; r['took'] = h if h is not None else END
    o = {}; md = lambda q: round(float(np.median(q)), 2) if len(q) else None; P = [r for r in R if r['kind'] == 'person']; Q = [r for r in R if r['kind'] == 'quiet']
    for c in 'ABC': a = [r for r in P if r['cond'] == c]; b = [r for r in Q if r['cond'] == c]; o[c] = dict(scenes=len(a), middle=md([r['took'] for r in a]), mean=round(float(np.mean([r['took'] for r in a])), 2) if a else None, missed=sum(not r['noticed'] for r in a), quiet=len(b), nothing=sum(bool(r['press']) for r in b), nothing_with_false_call=sum(bool(r['press']) for r in b if r['lie']), too_early=sum(any(p <= .25 for p in r['press']) for r in a), digits_wrong=sum(r['answer'] != r['digit'] for r in a + b))
    g = {}
    for r in P: g.setdefault(r['group'], {})[r['cond']] = r['took']
    for n, x, y in (('system', 'A', 'C'), ('cue', 'B', 'C'), ('clear_view', 'A', 'B')):
        d = np.array([v[x] - v[y] for v in g.values() if x in v and y in v])
        if not len(d): continue
        p = float(np.mean([abs((d * s).mean()) >= abs(d.mean()) - 1e-9 for s in (np.array(q) for q in itertools.product((1, -1), repeat=len(d)))])) if len(d) <= 15 else None; fair = o[y]['nothing'] <= o[x]['nothing'] + 1; o[n] = dict(groups=len(d), faster_s=round(float(d.mean()), 2), chance=round(p, 4), better_in=int((d > 0).sum()), worse_in=int((d < 0).sum()), verdict='yes' if p <= .025 and d.mean() > 0 and fair else 'worse' if p <= .025 and d.mean() < 0 else 'not decided')
    return o


def main():
    D = os.path.join(HOME, 'eye_test2'); f = os.path.join(D, 'complete.txt')
    if not os.path.exists(f): print('Unpacking the test, only the first time ...', flush=True); P = sorted(glob.glob(os.path.join(HOME, 'pieces', 'eye_test2.tar.*'))); tarfile.open(fileobj=io.BytesIO(b''.join(open(p, 'rb').read() for p in P))).extractall(HOME, filter='data'); open(f, 'w').write('ok')
    J = json.load(open(os.path.join(D, 'scenes.json'))); M = J['scenes']; TRY = json.load(open(os.path.join(D, 'practice.json'))); os.makedirs(os.path.join(HOME, 'log'), exist_ok=True); n = len(glob.glob(os.path.join(HOME, 'log', 'eyetest2_*.json'))) + 1; R = []; whole = False
    save = lambda: json.dump(dict(round=J['round'], whole=whole, when=datetime.datetime.now().isoformat(timespec='minutes'), result=count(R) if whole else None, scenes=R), open(os.path.join(HOME, 'log', f'eyetest2_{n:02d}.json'), 'w'), default=float)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1600, 900); cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        page(['Do you see a person?', 'You see short night scenes. As soon as you see a person: press SPACE.', 'Only when you see him yourself. Sometimes nobody is there.', 'We try it first.   SPACE  start'], small='ESC stops at any time.')
        p = next(m for m in TRY if m['kind'] == 'person')
        while not scene(D, p, False)['press']: page(['You did not press SPACE', 'There was a person. Press SPACE as soon as you see him.', 'SPACE  once more'])
        page(['Very good. Now with the digit', 'At the start a digit lights up below the road, only for a moment.', '1.  Read the digit.     2.  Look at the road.     3.  Person: SPACE.', 'Then you type the digit. That is all, no counting.', 'SPACE  try it'])
        for m in TRY: scene(D, m)
        page(['One more thing', 'Sometimes the picture is dark as it is, sometimes the system makes it clearer.', 'Sometimes a soft light and a ring call you. They can be WRONG.', 'So press only when you see the person yourself.', f'{len(M)} scenes, about 6 minutes, two pauses.   SPACE  start'])
        for i, m in enumerate(M):
            if i and i % ((len(M) + 2) // 3) == 0: page([f'Pause. {i} of {len(M)} done', 'Rest your eyes for a moment.', 'SPACE  go on'])
            r = scene(D, m); R.append(dict(id=m['id'], src=m['src'], kind=m['kind'], cond=m['cond'], group=m['group'], lie=m['lie'], digit=m['digit'], **r)); save()
        whole = True; o = count(R); save(); w = lambda q: {'yes': 'Yes', 'worse': 'No, worse', 'not decided': 'Not decided'}[q['verdict']]
        page(['Done, thank you!', f"You saw the person after:   eyes only {o['A']['middle']:.1f} s     clear view {o['B']['middle']:.1f} s     clear view and light {o['C']['middle']:.1f} s", f"Missed:   {o['A']['missed']}     {o['B']['missed']}     {o['C']['missed']}   of {o['A']['scenes']} each", f"Does the whole system help you?   {w(o['system'])}.", f"Does the light add something to the clear view?   {w(o['cue'])}.", 'SPACE  end'], small='One driver: a first sign, no proof.')
    except KeyboardInterrupt: print('Stopped. What you did so far is saved.')
    cv2.destroyAllWindows(); print('End. Write "done" to Claude.')


if __name__ == '__main__': main()

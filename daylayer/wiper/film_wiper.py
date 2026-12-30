"""film of the virtual wiper with handover. usage: python film_wiper.py <data> <detections> <out.mp4> <wiper.pkl> [still seconds ...]"""
import sys, os, json, pickle; H1 = os.path.dirname(os.path.abspath(__file__)); PK = sys.argv[4]; ST = [float(v) for v in sys.argv[5:]]; sys.argv = sys.argv[:4]; sys.path.insert(0, os.path.join(H1, '..', 'joined')); sys.path.insert(1, H1)
import film as F; from film import font, np, cv2, text; from memory import Memory; import blade
F.ST = ST; F.SC[:] = [('Light_Rain/2025_07_16_20_56_54', 0, 58, 6), ('Light_Snow/2025_02_12_05_13_16', 60, 131, 6)]; F.ON[:] = [-9, 0]; EV, SW = blade.EVERY, blade.SWEEP; K = pickle.load(open(PK, 'rb'))['keep']


def data():
    o = {}
    for n in [s[0] for s in F.SC]:
        d = F.DR[n]; M = Memory(d); fr = []; back = {}
        for k in range(d.n):
            e = K[f'{n}/{k}']; S = []
            for v in M.step(k, e['al'] + [[*p[:6], 0., 1.] for p in e['pl']]):
                b = v[1]; ar = lambda q: (q[2] - q[0]) * (q[3] - q[1]); s = 0 if any(abs(p[2] - b[0]) + abs(p[3] - b[1]) < .01 for p in e['pl']) else 1
                if not any(max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1])) > .7 * min(ar(b), ar(c)) for _, c, _ in S): S.append((v[0], b, s))
            R = d.radar(k); fr.append(dict(vis=S, places=[(m['id'], M.local(m), d.t[k] - m['seen'], m['n']) for m in M.TR], R={a: R[a] for a in ('u', 'z', 'res', 'v')}, ego=R['ego'], t=d.t[k]))
        o[n] = fr
    return o


def state(t):
    th, ca = t % EV, (t - EV // 2) % EV; return th if th < SW else None, ca if ca < SW else None
def hook(what, q, t, a, b):
    th, ca = state(t); GR, OR, SO = (120, 220, 120), (60, 170, 255), (150, 150, 150)
    if what == 'pictures':
        if ca is not None: a = blade.wiped(a, ca - .5, False)
        if th is not None: b = blade.wiped(b, th - .5, True)
        return a, b
    main = 'Thermal is the main eye' if ca is not None else 'Normal camera, radar and memory take over' if th is not None else 'All eyes open'
    y = 946; text(a, [(F.RX, y, main, font(21, 'SemiBold'), (245, 243, 238), 'lm')])
    for i, (nm, s) in enumerate((('Normal camera', 'wiped' if ca is not None else 'main eye' if th is not None else 'on'), ('Thermal camera', 'wiped' if th is not None else 'main eye' if ca is not None else 'on'), ('Radar', 'helps' if th is not None or ca is not None else 'on'))):
        c = OR if s == 'wiped' else GR if s in ('main eye', 'helps') else SO; yy = y + 34 + i * 29; cv2.circle(a, (F.RX + 9, yy), 7, c, -1, 16); text(a, [(F.RX + 28, yy, nm, font(18), (200, 200, 200), 'lm'), (F.RX + F.RW - 4, yy, s, font(18, 'SemiBold'), c[::-1], 'rm')])
F.HOOK = hook


def pictures():
    w, g, y = (245, 243, 238), (165, 165, 165), (255, 200, 40); e = json.load(open(os.path.join(H1, 'results', 'wiper.json'))); p = lambda v: f'{v:.0f} %'
    yield ('card', [(960, 470, 'Night Confidence', font(76, 'SemiBold'), w, 'mm'), (960, 550, 'One eye is wiped. The other one takes over.', font(32), (190, 190, 190), 'mm'), (960, 604, 'Virtual wiper on real night recordings', font(24, 'Regular'), (150, 150, 150), 'mm')], 80)
    C = [[(0, 'Night rain. A person crosses.', 'The wipers take turns, so one eye is always open.'), (10, 'Normal camera wiped: thermal is the main eye.', 'The person stays marked while the blade crosses.'), (14, 'Both eyes open again.', ''), (20, 'Thermal camera wiped: the others take over.', 'Dashed box: remembered behind the blade. Here it is the false alarm at the car.'), (24, 'Both eyes open again.', ''), (30, 'Normal camera wiped: thermal is the main eye.', ''), (34, 'The person leaves the picture.', 'The memory keeps the place beside the car.')], [(60, 'Night snow. People cross in front of us.', 'The same handover, every second.')]]
    for q, (n, a, b, m) in enumerate(F.SC):
        for i in range((b - a) * m): yield ('scene', q, a + i / m, i, (b - a) * m, C[q])
    L = [(110, 90, 'People known while a wiper moves', font(38, 'SemiBold'), w, 'lm'), (1000, 200, 'Blade', font(26), g, 'mm'), (1300, 200, 'Fully covered', font(26), g, 'mm'), (1620, 200, 'False boxes per 100 pictures', font(26), g, 'mm')]
    A = lambda k: e[k]['all']
    for j, (k, nm) in enumerate(((None, 'No wiper'), ('1 together', 'Both wiped at the same time'), ('2 taking turns', 'Taking turns'), ('3 handover', 'Taking turns, with handover'))):
        c = y if k == '3 handover' else w; r = A('blade ' + (k or '3 handover')); v = [r['no_wiper'], A('full 3 handover')['no_wiper'], r['false_no_wiper']] if k is None else [r['with_memory_places'], A('full ' + k)['with_memory_places'], r['false_wiper']]
        L += [(110, 290 + j * 105, nm, font(34, 'SemiBold' if k == '3 handover' else 'Medium'), c, 'lm')] + [(x, 290 + j * 105, s, font(52, 'SemiBold'), c, 'mm') for x, s in ((1000, p(v[0])), (1300, p(v[1])), (1620, f'{v[2]:.0f}'))]
    L += [(110, 770, 'Taking turns and the memory bring most of it.', font(28), w, 'lm'), (110, 820, 'The handover itself helps mainly when the thermal camera is completely covered.', font(26, 'Regular'), g, 'lm'), (110, 900, '16 night drives with snow, rain and dry roads. One repair was made after the first count. False boxes are for the blade.', font(24, 'Regular'), g, 'lm')]; yield ('card', L, 270)
    yield ('card', [(160, 330 + i * 56, s, font(28), w, 'lm') for i, s in enumerate(('The wiper is drawn into the recordings. No real wiper was built or tested.', 'The drops stay in the picture: cleaning itself was not simulated.', 'Calculated afterwards from recorded drives. Not live and not a driving aid.', 'Brightened night pictures, half speed, pictures in between are calculated.'))] + [(160, 640, 'Data: DSERT-RoLL dataset (Jeong et al.), CC BY-NC 4.0, pictures modified. Number plates and faces cannot be read.', font(21, 'Regular'), g, 'lm'), (160, 674, 'Independent student project by Saga Dileep Sai, made with AI help.', font(21, 'Regular'), g, 'lm')], 170)


F.main(pictures, data)

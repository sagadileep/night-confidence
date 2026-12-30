"""film of the night exam in snow. usage: python film_snow.py <data> <old detections> <out.mp4> <exam detections> [still seconds ...]"""
import sys, os, json, pickle; EX = sys.argv[4]; ST = [float(v) for v in sys.argv[5:]]; sys.argv = sys.argv[:4]
import film as F; from film import font, H, np; from memory import Memory
F.ST = ST; F.SPEED = 'slowed down'; W = 'Light_Snow/2025_02_12_'; F.SC[:] = [(W + '04_41_57', 0, 42, 6), (W + '05_13_16', 48, 131, 5), (W + '04_56_25', 96, 126, 5)]; F.ON[:] = [11, 48, 96]


def data():
    c = '/tmp/film_snow.pkl'
    if os.path.exists(c): return pickle.load(open(c, 'rb'))
    a = sys.argv; sys.argv = ['exam.py', a[1], a[2], EX]; import exam as E; sys.argv = a; names = [s[0] for s in F.SC]; R = E.frozen(('cam', 'radar', 'memory'), 1, names); TH = json.load(open(os.path.join(H, 'results', 'night_exam.json')))['JOINED']['fixed_limit']; o = {}
    for n in names:
        d = E.D[n]; M = Memory(d); fr = []
        for k in range(d.n):
            S = []
            for v in M.step(k, [x for x in R[f'{n}/{k}'] if x[0] > TH]):
                b = v[1]; ar = lambda q: (q[2] - q[0]) * (q[3] - q[1])
                if not any(max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1])) > .7 * min(ar(b), ar(c)) for _, c, _ in S): S.append(v)
            fr.append(dict(vis=S, places=[(m['id'], M.local(m), d.t[k] - m['seen'], m['n']) for m in M.TR], R={a: E.On[n][k]['R'][a] for a in ('u', 'z', 'res', 'v')}, ego=E.On[n][k]['R']['ego'], t=d.t[k]))
        o[n] = fr
    pickle.dump(o, open(c, 'wb')); return o


def pictures():
    w, g, y = (245, 243, 238), (165, 165, 165), (255, 200, 40); e = json.load(open(os.path.join(H, 'results', 'night_exam.json'))); p = lambda v: f'{100 * v:.0f} %'
    yield ('card', [(960, 470, 'Night Confidence', font(76, 'SemiBold'), w, 'mm'), (960, 550, 'Snow at night. The system had never seen snow before.', font(32), (190, 190, 190), 'mm'), (960, 604, 'Real recordings, Korea, February 2025', font(24, 'Regular'), (150, 150, 150), 'mm')], 80)
    C = [[(0, 'Is there somebody on the road?', 'The normal camera, with melted snow on the glass.'), (11, 'Yes, two people. One right beside our lane.', 'Found by heat, in weather the system was never trained on.'), (30, 'Out of the picture, still remembered.', '')],
         [(48, 'People cross in front of us, right to left.', 'Outlines from the thermal camera, distance from radar and size.'), (100, 'Grey means calm.', 'We roll slowly, so they are more than 5 seconds away.')],
         [(96, 'Here it still fails: a person found, then lost again.', 'Wet snow on both cameras. The thermal picture shows only a faint shape.')]]
    for q, (n, a, b, m) in enumerate(F.SC):
        for i in range((b - a) * m): yield ('scene', q, a + i / m, i, (b - a) * m, C[q])
    L = [(110, 90, 'The exam: 32 night drives the system had never seen', font(38, 'SemiBold'), w, 'lm'), (1040, 200, 'People found in snow', font(26), g, 'mm'), (1480, 200, 'False alarms per 100 pictures', font(26), g, 'mm')]
    for j, (k, nm) in enumerate((('normal camera', 'Normal camera alone'), ('old thermal', 'Thermal camera, first detector'), ('both thermal', 'Both thermal detectors together'), ('JOINED', 'Everything joined'))):
        c = y if k == 'JOINED' else w; L += [(110, 290 + j * 105, nm, font(34, 'SemiBold' if k == 'JOINED' else 'Medium'), c, 'lm'), (1040, 290 + j * 105, p(e[k]['snow_found_fixed']), font(52, 'SemiBold'), c, 'mm'), (1480, 290 + j * 105, f"{100 * e[k]['false_per_picture_fixed']:.0f}", font(52, 'SemiBold'), c, 'mm')]
    L += [(110, 770, 'Nothing was adjusted for this exam: alarm limits fixed before, one try.', font(28), w, 'lm'), (110, 820, f"With equally many false alarms for all: joined {p(e['JOINED']['snow_found_equal_false_alarms'])}, both thermal detectors {p(e['both thermal']['snow_found_equal_false_alarms'])}.", font(26, 'Regular'), g, 'lm'), (110, 900, '223 labelled moments of 11 people, half of them from one crossing. 15 snow, 9 rain and 8 dry drives.', font(24, 'Regular'), g, 'lm')]; yield ('card', L, 270)
    yield ('card', [(160, 330 + i * 56, s, font(28), w, 'lm') for i, s in enumerate(('Calculated afterwards from recorded drives. Not live and not a driving aid.', 'Tonight\'s own picture, brightened. Pictures between the recorded ones (10 per second) are calculated.', 'Three chosen scenes, played slower than real. The numbers come from all 32 drives.'))] + [(160, 590, 'Data: DSERT-RoLL dataset (Jeong et al.), CC BY-NC 4.0, pictures modified. Number plates and faces cannot be read.', font(21, 'Regular'), g, 'lm'), (160, 624, 'Independent student project by Saga Dileep Sai, made with AI help.', font(21, 'Regular'), g, 'lm')], 170)


F.main(pictures, data)

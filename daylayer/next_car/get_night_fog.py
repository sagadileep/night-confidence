"""Gets only the night pictures we need out of the 580 GB dataset "Seeing Through Fog" (Ulm).
It reads the table of contents of the big zip, then only the needed pieces (the pictures lie in zips inside the big zip). Nothing is uploaded anywhere. The password is typed here and not saved.

  py get_night_fog.py            step 1: table of contents, shows how much is needed
  py get_night_fog.py get        step 2: downloads the needed files (can be stopped and started again)
"""
import sys, os, struct, zlib, csv, getpass, base64, time, urllib.request as U, urllib.error, concurrent.futures as cf
BASE = os.environ.get('FOG_URL', 'https://cloudstore.uni-ulm.de/training/DENSE/'); NAME = 'SeeingThroughFogCompressed'; VOL = int(os.environ.get('FOG_VOLUMES', 18)); OUT = os.environ.get('FOG_OUT', 'fog_night')
LISTS = os.environ.get('FOG_LISTS', 'https://raw.githubusercontent.com/princeton-computational-imaging/SeeingThroughFog/master/splits/'); NIGHT = ['train_clear_night', 'val_clear_night', 'test_clear_night', 'light_fog_night', 'dense_fog_night', 'snow_night']
PICTURES = ['fir_axis', 'cam_stereo_left_lut']; SMALL = ['gt_labels', 'radar_targets', 'filtered_relevant_can_data', 'weather_station', 'road_friction']      # thermal, camera; labels, radar, speed, weather, road
AUTH = {}


class NoAuthElsewhere(U.HTTPRedirectHandler):
    def redirect_request(s, req, fp, code, msg, headers, newurl):
        if U.urlparse(newurl).hostname != U.urlparse(BASE).hostname: raise SystemExit(f'STOP: the server sends us to another page ({U.urlparse(newurl).hostname}). Tell Claude this message, not your password.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)
OP = U.build_opener(NoAuthElsewhere)


def ask(url, a=None, b=None, head=False):
    """bytes a..b (b not included) of a file on the server"""
    for k in range(7):
        r = U.Request(url, method='HEAD' if head else 'GET', headers=dict(AUTH) if url.startswith(BASE) else {})
        if a is not None: r.add_header('Range', f'bytes={a}-{b - 1}')
        try:
            with OP.open(r, timeout=60) as x:
                if head: return int(x.headers['Content-Length'])
                if a is not None and x.status != 206: raise SystemExit('STOP: the server gives only whole files, no pieces. Tell Claude this message.')
                d = x.read()
                if a is not None and len(d) != b - a: raise OSError('cut off')
                return d
        except urllib.error.HTTPError as e:
            if e.code == 401 and url.startswith(BASE):
                if AUTH: print('Name or password not accepted.')
                u = input('User name from the Ulm e-mail: '); p = getpass.getpass('Password (you see nothing while typing): '); AUTH['Authorization'] = 'Basic ' + base64.b64encode(f'{u}:{p}'.encode()).decode(); continue
            if e.code in (403, 404): raise SystemExit(f'STOP: {e.code} for {url.split("/")[-1]}. Is the access still valid?')
            time.sleep(2 ** k)
        except (OSError, urllib.error.URLError): time.sleep(2 ** k)
    raise SystemExit('STOP: no connection. Start again later, finished files are kept.')


class Zip:
    """a zip in several pieces. A piece is a function (from, to) -> bytes with its size, so a piece can be a file on the server or lie inside another zip"""
    def __init__(s, pieces): s.P = pieces
    def read(s, i, o, n):
        """n bytes from piece i at offset o, going on in the next piece if needed"""
        d = b''
        while n > 0:
            if i >= len(s.P): break
            get, size = s.P[i]
            if o >= size: o -= size; i += 1; continue
            t = min(n, size - o); d += get(o, o + t); n -= t; o += t
        return d
    def contents(s):
        """the table of contents at the end of the zip: name, piece, offset, packed size, size, method, checksum"""
        get, size = s.P[-1]; n = min(size, 70000); t = get(size - n, size); p = t.rfind(b'PK\5\6')
        if p < 0: raise SystemExit('STOP: end of the zip not found. Tell Claude this message.')
        _, d0, _, cnt, ln, off, _ = struct.unpack('<HHHHIIH', t[p + 4:p + 22]); q = t.rfind(b'PK\6\7', 0, p)
        if q >= 0:
            dz, oz = struct.unpack('<IQ', t[q + 4:q + 16]); z = s.read(dz, oz, 56); assert z[:4] == b'PK\6\6'; d0, = struct.unpack('<I', z[20:24]); cnt, ln, off = struct.unpack('<QQQ', z[32:56])
        b = s.read(d0, off, ln); E = []; p = 0
        while p < len(b) and b[p:p + 4] == b'PK\1\2':
            m, = struct.unpack('<H', b[p + 10:p + 12]); crc, c, u, nl, xl, cl, d = struct.unpack('<IIIHHHH', b[p + 16:p + 36]); o, = struct.unpack('<I', b[p + 42:p + 46]); nm = b[p + 46:p + 46 + nl].decode('utf8', 'replace'); x = b[p + 46 + nl:p + 46 + nl + xl]; j = 0
            while j + 4 <= len(x):
                t, l = struct.unpack('<HH', x[j:j + 4]); v = x[j + 4:j + 4 + l]; j += 4 + l
                if t == 1:
                    r = 0
                    if u == 0xFFFFFFFF: u, = struct.unpack('<Q', v[r:r + 8]); r += 8
                    if c == 0xFFFFFFFF: c, = struct.unpack('<Q', v[r:r + 8]); r += 8
                    if o == 0xFFFFFFFF: o, = struct.unpack('<Q', v[r:r + 8]); r += 8
                    if d == 0xFFFF: d, = struct.unpack('<I', v[r:r + 4])
            if not nm.endswith('/'): E.append((nm, d, o, c, u, m, crc))
            p += 46 + nl + xl + cl
        if len(E) == 0 or p < ln: raise SystemExit('STOP: table of contents looks wrong. Tell Claude this message.')
        return E
    def start(s, e):
        h = s.read(e[1], e[2], 30); assert h[:4] == b'PK\3\4', e[0]; nl, xl = struct.unpack('<HH', h[26:30]); return e[2] + 30 + nl + xl
    def part(s, e):
        """a file that is only stored in this zip, as a piece of its own"""
        if e[5] != 0: raise SystemExit(f'STOP: {e[0]} is packed twice. Tell Claude this message.')
        o = s.start(e); return (lambda a, b: s.read(e[1], o + a, b - a), e[4])


def piece(name): u = BASE + name; return (lambda a, b: ask(u, a, b), ask(u, head=True))


def fetch(z, folder, e):
    nm, d, o, c, u, m, crc = e; q = os.path.abspath(os.path.join(OUT, folder, os.path.basename(nm.replace('\\', '/'))))
    if not q.startswith(os.path.abspath(OUT)): return 0
    if os.path.exists(q) and os.path.getsize(q) == u: return 0
    h = z.read(d, o, 30 + len(nm.encode()) + 300 + c); assert h[:4] == b'PK\3\4', nm; nl, xl = struct.unpack('<HH', h[26:30]); s = 30 + nl + xl
    if len(h) < s + c: h += z.read(d, o + len(h), s + c - len(h))
    r = h[s:s + c]; r = r if m == 0 else zlib.decompress(r, -15) if m == 8 else None
    if r is None or zlib.crc32(r) != crc: raise RuntimeError(f'{nm}: broken')
    os.makedirs(os.path.dirname(q), exist_ok=True); open(q + '.part', 'wb').write(r); os.replace(q + '.part', q); return c


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); L = os.path.join(OUT, 'contents.csv'); want = set()
    for n in NIGHT:
        for l in ask(LISTS + n + '.txt').decode().split(): want.add(l.strip().replace(',', '_'))
    print(len(want), 'night moments on the lists of the dataset')
    Z = Zip([piece(NAME + ('.zip' if i == VOL else f'.z{i + 1:02d}')) for i in range(VOL + 1)]); print('Connected. Reading the tables of contents ...')
    if not os.path.exists(L):
        csv.writer(open(L + '.part', 'w', newline='', encoding='utf8')).writerows(Z.contents()); os.replace(L + '.part', L)
    E = [(r[0], *map(int, r[1:])) for r in csv.reader(open(L, encoding='utf8'))]; G = []; F = {}
    def add(k, z, folder, e): G.append((z, folder, e)); a = F.setdefault(k, [0, 0]); a[0] += 1; a[1] += e[3]
    for e in E:                                                          # small things completely: labels, radar, speed, weather, road, camera data
        p = e[0].split('/')
        if p[-1].endswith('.json') or p[-1] == 'labeltool_labels.zip' or (len(p) > 2 and p[-2] in SMALL and p[-1].endswith('.zip')): add('small things', Z, 'small', e)
    for f in PICTURES:                                                   # pictures only of the night moments, out of the zip inside the zip
        I = sorted((e for e in E if e[0].split('/')[-2:-1] == [f] and e[0].rsplit('.', 1)[-1][:1] == 'z'), key=lambda e: (e[0].endswith('.zip'), e[0]))
        if not I or [e[0].rsplit('.', 1)[-1] for e in I] != [f'z{i + 1:02d}' for i in range(len(I) - 1)] + ['zip']: raise SystemExit(f'STOP: pieces of {f} are missing. Tell Claude this message.')
        z = Zip([Z.part(e) for e in I]); T = z.contents(); H = [e for e in T if e[0].split('/')[-1].rsplit('.', 1)[0] in want and '__MACOSX' not in e[0]]
        print(f'{f}: {len(T)} pictures in all, {len(H)} at night. Example: {T[len(T) // 2][0]}'); [add(f, z, f, e) for e in H]
    print('\nwe need:'); [print(f'  {k:24s} {v[0]:6d} files {v[1] / 1e9:7.1f} GB') for k, v in F.items()]; T = sum(e[3] for _, _, e in G); print(f'  together {T / 1e9:.1f} GB')
    few = [f for f in PICTURES if F.get(f, [0])[0] < len(want) / 2]
    if few: raise SystemExit(f'STOP: found too few night pictures ({", ".join(few)}). Copy this text to Claude (there is no password in it).')
    if 'get' not in sys.argv[1:]: print('\nNothing downloaded yet. To download: py get_night_fog.py get'); sys.exit()
    import shutil; free = shutil.disk_usage(OUT).free
    if free < T * 1.1 + 5e9: raise SystemExit(f'STOP: only {free / 1e9:.0f} GB free on this disk.')
    done = got = bad = 0; t0 = time.time(); print('\nDownloading. You can stop with Ctrl+C and start again later.')
    with cf.ThreadPoolExecutor(4) as x:
        J = [x.submit(fetch, *g) for g in G]
        try:
            for j in cf.as_completed(J):
                try: got += j.result()
                except (RuntimeError, AssertionError, zlib.error) as z: bad += 1; print('\n', z)
                done += 1; w = time.time() - t0; print(f'  {done} of {len(G)} files, {got / 1e9:.2f} GB, {got / 1e6 / max(w, 1):.1f} MB/s, about {w / done * (len(G) - done) / 60:.0f} min left   ', end='\r', flush=True)
        except BaseException: [j.cancel() for j in J]; raise
    print(f'\nReady. {bad} broken files.' + (' Start it again to repeat them.' if bad else ''))

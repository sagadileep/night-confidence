"""Gets only the night pictures we need out of the 580 GB dataset "Seeing Through Fog" (Ulm).
It reads the table of contents of the big zip, then only the needed pieces. Nothing is uploaded anywhere. The password is typed here and not saved.

  python get_night_fog.py            step 1: table of contents, shows how much is needed
  python get_night_fog.py get        step 2: downloads the needed files (can be stopped and started again)
"""
import sys, os, struct, zlib, csv, getpass, base64, time, urllib.request as U, urllib.error, concurrent.futures as cf
BASE = os.environ.get('FOG_URL', 'https://cloudstore.uni-ulm.de/training/DENSE/'); NAME = 'SeeingThroughFogCompressed'; VOL = int(os.environ.get('FOG_VOLUMES', 18)); OUT = os.environ.get('FOG_OUT', 'fog_night')
LISTS = os.environ.get('FOG_LISTS', 'https://raw.githubusercontent.com/princeton-computational-imaging/SeeingThroughFog/master/splits/'); NIGHT = ['train_clear_night', 'val_clear_night', 'test_clear_night', 'light_fog_night', 'dense_fog_night', 'snow_night']
FOLDERS = ['fir_axis', 'radar_targets', 'cam_stereo_left_lut', 'gt_labels', 'labeltool_labels', 'filtered_relevant_can_data']      # thermal, radar, camera, labels, weather, speed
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


def vol(i): return BASE + NAME + ('.zip' if i == VOL else f'.z{i + 1:02d}')
SIZE = {}
def size(i):
    if i not in SIZE: SIZE[i] = ask(vol(i), head=True)
    return SIZE[i]
def read(i, o, n):
    """n bytes from volume i at offset o, going on in the next volume if needed"""
    d = b''
    while n > 0:
        if o >= size(i): o -= size(i); i += 1; continue
        t = min(n, size(i) - o); d += ask(vol(i), o, o + t); n -= t; o += t
    return d


def contents():
    """the table of contents at the end of the zip"""
    s = size(VOL); n = min(s, 70000); t = ask(vol(VOL), s - n, s); p = t.rfind(b'PK\5\6')
    if p < 0: raise SystemExit('STOP: end of the zip not found. Tell Claude this message.')
    _, d0, _, cnt, ln, off, _ = struct.unpack('<HHHHIIH', t[p + 4:p + 22]); q = t.rfind(b'PK\6\7', 0, p)
    if q >= 0:
        dz, oz = struct.unpack('<IQ', t[q + 4:q + 16]); z = read(dz, oz, 56); assert z[:4] == b'PK\6\6'; d0, = struct.unpack('<I', z[20:24]); cnt, ln, off = struct.unpack('<QQQ', z[32:56])
    print(f'table of contents: {cnt} files, {ln / 1e6:.0f} MB'); b = b''; i, o = d0, off
    while len(b) < ln:
        k = min(8_000_000, ln - len(b)); b += read(i, o, k); o += k
        while o >= size(i) and len(b) < ln: o -= size(i); i += 1
        print(f'  {len(b) / 1e6:.0f} MB', end='\r', flush=True)
    E = []; p = 0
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
    if len(E) == 0 or abs(len(E) - cnt) > cnt: raise SystemExit('STOP: table of contents looks wrong. Tell Claude this message.')
    return E


def fetch(e):
    nm, d, o, c, u, m, crc = e; q = os.path.abspath(os.path.join(OUT, *[x for x in nm.replace('\\', '/').split('/') if x not in ('', '.', '..')]))
    if not q.startswith(os.path.abspath(OUT)): return 0
    if os.path.exists(q) and os.path.getsize(q) == u: return 0
    h = read(d, o, 30 + len(nm.encode()) + 300 + c); assert h[:4] == b'PK\3\4', nm; nl, xl = struct.unpack('<HH', h[26:30]); s = 30 + nl + xl
    if len(h) < s + c: h += read(d, o + len(h), s + c - len(h))
    r = h[s:s + c]; r = r if m == 0 else zlib.decompress(r, -15) if m == 8 else None
    if r is None or zlib.crc32(r) != crc: raise RuntimeError(f'{nm}: broken')
    os.makedirs(os.path.dirname(q), exist_ok=True); open(q + '.part', 'wb').write(r); os.replace(q + '.part', q); return c


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); L = os.path.join(OUT, 'contents.csv'); want = set()
    for n in NIGHT:
        for l in ask(LISTS + n + '.txt').decode().split():
            want.add(l.strip().replace(',', '_'))
    print(len(want), 'night moments on the lists of the dataset')
    if not os.path.exists(L):
        E = contents(); csv.writer(open(L + '.part', 'w', newline='', encoding='utf8')).writerows(E); os.replace(L + '.part', L)
    E = [(r[0], *map(int, r[1:])) for r in csv.reader(open(L, encoding='utf8'))]; F = {}; G = []
    for e in E:
        p = e[0].replace('\\', '/').split('/'); f = next((x for x in p[:-1] if x in FOLDERS), None); s = p[-1].rsplit('.', 1)[0]
        whole = os.path.basename(p[-1]).startswith(('labeltool_labels', 'gt_labels'))                      # these may be zips of their own
        if whole or (f and any(k in want for k in (s, s[:25], s[-25:]))): G.append(e); a = F.setdefault(f or p[-1], [0, 0]); a[0] += 1; a[1] += e[3]
    A = {}
    for e in E: a = A.setdefault('/'.join(e[0].replace('\\', '/').split('/')[:-1])[:60], [0, 0]); a[0] += 1; a[1] += e[3]
    print('\nin the whole dataset:'); [print(f'  {k:60s} {v[0]:7d} files {v[1] / 1e9:8.1f} GB') for k, v in sorted(A.items())]
    print('\nwe need:'); [print(f'  {k:60s} {v[0]:7d} files {v[1] / 1e9:8.1f} GB') for k, v in sorted(F.items())]; T = sum(e[3] for e in G); print(f'  together {T / 1e9:.1f} GB')
    if 'get' not in sys.argv[1:]: print('\nNothing downloaded yet. Copy this text to Claude (there is no password in it).'); sys.exit()
    import shutil; free = shutil.disk_usage(OUT).free
    if free < T * 1.1 + 5e9: raise SystemExit(f'STOP: only {free / 1e9:.0f} GB free on this disk.')
    [size(i) for i in range(VOL + 1)]                                    # asks for the password once, before four downloads start
    done = got = bad = 0; t0 = time.time()
    with cf.ThreadPoolExecutor(4) as x:
        for j in cf.as_completed([x.submit(fetch, e) for e in G]):
            try: got += j.result()
            except (RuntimeError, AssertionError) as z: bad += 1; print('\n', z)
            done += 1; print(f'  {done} of {len(G)} files, {got / 1e9:.2f} GB, {got / 1e6 / max(time.time() - t0, 1):.1f} MB/s   ', end='\r', flush=True)
    print(f'\nReady. {bad} broken files.' + (' Start it again to repeat them.' if bad else ''))

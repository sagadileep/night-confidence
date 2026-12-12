"""Cut a small training + test package from the ZUT FIR ADAS Germany zip (about 20 GB -> under 1 GB).

  train/  the two Hamburg drives (day, 13:30 and 14:08), every 2nd labelled frame (neighbouring
          frames are near copies). Never used for testing.
  test/   the three Berlin night drives, every labelled frame, with carParams.csv (speed).
          Never used for training.
Only the 8-bit annotation JPEGs and their label .txt files are copied.

usage: python zut_cut.py Germany.zip out.zip [train|test]   (run once for each part; appends)
"""
import json, re, sys, zipfile

TRAIN = ['Germany/Hamburg/2019-12-01_13.30.01_done/', 'Germany/Hamburg->Berlin/2019-12-01_14.08.15_done/']
TEST = ['Germany/Berlin/2019-11-16_23.08.04_done/', 'Germany/Berlin/2019-11-16_23.14.28_done/',
        'Germany/Berlin->Sczcecin/2019-11-16_23.57.38_done/']
tag = lambda d: re.sub(r'[^A-Za-z0-9_.]+', '_', d.strip('/').split('Germany/')[1])
idx = lambda n: int(re.search(r'frameIndex_(\d+)_', n).group(1))

src, dst, part = sys.argv[1], sys.argv[2], sys.argv[3]
z = zipfile.ZipFile(src); names = z.namelist(); nameset = set(names)
out = zipfile.ZipFile(dst, 'a', zipfile.ZIP_STORED)
have = set(out.namelist())
manifest = {}
for d in (TRAIN if part == 'train' else TEST):
    jpgs = sorted((n for n in names if n.startswith(d + 'annotations/') and n.endswith('.jpg')), key=idx)
    if part == 'train':
        jpgs = jpgs[::2]
    t = tag(d); manifest[t] = d
    for n in jpgs:
        base = f'{part}/{t}/{n.rsplit("/", 1)[1]}'
        if base in have: continue
        out.writestr(base, z.read(n))
        txt = n[:-4] + '.txt'
        out.writestr(base[:-4] + '.txt', z.read(txt) if txt in nameset else b'')
    if part == 'test':
        out.writestr(f'test/{t}/carParams.csv', z.read(d + 'carParams.csv'))
    print(part, t, len(jpgs), flush=True)
out.writestr(f'{part}/manifest.json', json.dumps(manifest))
out.close()

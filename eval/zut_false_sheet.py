import json, sys, zipfile, cv2, numpy as np
z = zipfile.ZipFile(sys.argv[1]); ex = json.load(open(sys.argv[2])); names = z.namelist()
tiles = []
for e in ex:
    n = next(x for x in names if x.startswith(e['drive'] + 'annotations/frameIndex_%d_' % e['frame']) and x.endswith('.jpg'))
    img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
    for b in e['boxes']:
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
    tiles.append(cv2.resize(img, (480, 360), interpolation=cv2.INTER_NEAREST))
rows = [np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(sys.argv[3], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])

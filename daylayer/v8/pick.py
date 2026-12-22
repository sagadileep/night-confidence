import sys;from view import *
M=np.load('M_063_012.npy')
have=lambda c:sorted(int(os.path.basename(p)[-6:-4]) for p in glob.glob(f'p012/{c}_*.npz'))
HV={c:have(c) for c in CAM}
CP={c:np.array([cam('012',c,g)[:3,3] for g in HV[c]]) for c in CAM}
def pick(E):
    o=[]
    for c in CAM:
        al=(CP[c]-E[:3,3])@E[:3,2]
        for w in dict(front_camera=(0,-1.4,1.4,-4,-8,-12,-17),front_left_camera=(0,-1.4,1.4,-3.5,3.5),front_right_camera=(0,-1.4,1.4,-3.5,3.5,-8,8),left_camera=(0,),right_camera=(0,))[c]:
            q=(c,HV[c][int(abs(al-w).argmin())])
            if q not in o:o.append(q)
    return o
if __name__=='__main__':
    o=[]
    for f in map(int,sys.argv[1:]):
        E=M@cam('063','front_camera',f);P=pick(E);print(P,gains('012',P));im,has,z=day2('012',E,P);o.append(fill(im,has,z).clip(0,255).astype(np.uint8))
    cv2.imwrite('/home/claude/dayl/look/s0.jpg',np.vstack(o))

import sys, cv2, glob, numpy as np; sys.path.insert(0, sys.argv[1])
import ev1, ev32, ev342, ev35
mods=[("v1",ev1,{}),("v3.2",ev32,dict(polish=True)),("v3.4.2",ev342,dict(polish=True)),("v3.5",ev35,dict(polish=True))]
MODELS={n:M.Models() for n,M,_ in mods}
rng=np.random.default_rng(0); res={n:[] for n,_,_ in mods}; sh={n:[] for n,_,_ in mods}
for p in sorted(glob.glob("artifacts/snaps5/*s_*.jpg"))[::2]:
    im=cv2.imread(p); L=im[:,:im.shape[1]//2].astype(np.float32)
    noisy=[np.clip(L+rng.normal(0,2.5,L.shape),0,255).astype(np.uint8) for _ in range(40)]
    for n,M,kw in mods:
        pp=M.Pipeline(M.Models() if n not in res or not res[n] else pp_models[n],1.0,"max",**kw) if False else M.Pipeline(MODELS[n],1.0,"max",**kw)
        outs=[]
        for f in noisy: outs.append(pp.process(f).astype(np.float32))
        pts=pp.prev; m=np.zeros(L.shape[:2],np.uint8)
        for a in (36,42): cv2.fillPoly(m,[pts[a:a+6].astype(np.int32)],255)
        m=cv2.dilate(m,np.ones((9,9),np.uint8))>0
        O=np.stack(outs[10:]); res[n].append(O.std(0)[m].mean())  # frame-to-frame wobble of the correction layer
        g0=cv2.cvtColor(noisy[-1],cv2.COLOR_BGR2GRAY).astype(np.float32); g1=cv2.cvtColor(outs[-1].astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)
        e=np.zeros(L.shape[:2],np.uint8)
        for a in (36,42): cv2.fillPoly(e,[pts[a:a+6].astype(np.int32)],255)
        e=cv2.erode(e,np.ones((3,3),np.uint8))>0
        sh[n].append(cv2.Laplacian(g1,cv2.CV_32F)[e].var()/max(cv2.Laplacian(g0,cv2.CV_32F)[e].var(),1e-6))
print("real eye (camera noise only) = ~2.5\nversion   eye vibration while staring still (lower=better)   sharpness (1.0=real)")
for n,_,_ in mods: print(f"{n:8s}  {np.mean(res[n]):8.2f}                                          {np.median(sh[n]):.2f}")

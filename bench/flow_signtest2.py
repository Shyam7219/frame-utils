import sys, os, json, glob, numpy as np, cv2; R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "versions"))
import eyelock_flow as F, boost
for rec in ("rec1","rec3"):
    TS=json.load(open(f"{R}/testset/{rec}/timestamps.json")); FS=sorted(glob.glob(f"{R}/testset/{rec}/*.jpg"))
    idx=[i for i,t in enumerate(TS) if 10<=t<20][::12]
    for hs in (1.0,-1.0):
        for vs in (1.0,-1.0):
            F.CFG.update(h_sign=hs, v_sign=vs, estimator="ethx"); res=[]
            for i in idx:
                p=F.Pipeline(); f=cv2.imread(FS[i])
                for _ in range(8): o=p.process(f)
                pin=boost.iris(f,p.prev); pout=boost.iris(o,p.prev)
                if pin is not None and pout is not None:
                    res.append((np.abs(pin[[0,2]]-.5).mean(), np.abs(pout[[0,2]]-.5).mean(), np.abs(pin[[1,3]]).mean(), np.abs(pout[[1,3]]).mean()))
            r=np.array(res); print(f"[{rec}] h_sign={hs:+.0f} v_sign={vs:+.0f}: horiz {r[:,0].mean():.3f}->{r[:,1].mean():.3f}  vert {r[:,2].mean():.3f}->{r[:,3].mean():.3f}", flush=True)

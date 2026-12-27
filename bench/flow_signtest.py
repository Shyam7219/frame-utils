import sys, os, json, glob, numpy as np, cv2; R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "versions"))
import eyelock_flow as F, boost
TS=json.load(open(f"{R}/testset/rec1/timestamps.json")); FS=sorted(glob.glob(f"{R}/testset/rec1/*.jpg"))
idx=[i for i,t in enumerate(TS) if 14<=t<20][::15]
for flip_h in (False, True):
    for flip_v in (False, True):
        res=[]
        for i in idx:
            p=F.Pipeline(); f=cv2.imread(FS[i])
            for _ in range(3): o=p.process(f)          # warm the tracker on this frame
            pts=p.prev; e=pts[36:48]
            pin=boost.iris(f,pts)
            # force a known turn = -(measured iris offset): use pipeline gaze but optionally flip signs
            g=p.gaze.copy()
            F.CFG["_fh"]=flip_h; F.CFG["_fv"]=flip_v
            p2=F.Pipeline(); p2.usual=p.usual; p2.n_usual=99; p2.gaze=np.array([g[0]*(-1 if flip_v else 1), g[1]*(-1 if flip_h else 1)]); p2.fade=1.
            o=p2.process(f); pout=boost.iris(o,pts)
            if pin is not None and pout is not None:
                # horizontal iris offset from eye centre (0.5) before/after, both eyes
                res.append((np.abs(pin[[0,2]]-.5).mean(), np.abs(pout[[0,2]]-.5).mean(), np.abs(pin[[1,3]]).mean(), np.abs(pout[[1,3]]).mean()))
        r=np.array(res); print(f"flip_h={flip_h} flip_v={flip_v}: horiz off {r[:,0].mean():.3f}->{r[:,1].mean():.3f}  vert off {r[:,2].mean():.3f}->{r[:,3].mean():.3f}", flush=True)

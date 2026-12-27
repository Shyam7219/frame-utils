import sys, os, json, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "versions"))
import phaseb as P, boost, ev1, cv2, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
boost.FILES = sorted(glob.glob(f'{R}/testset/rec1/*.jpg'))[300:360]; boost.TS = json.load(open(f'{R}/testset/rec1/timestamps.json'))[300:360]
m = ev1.Models()
st = boost.evaluate(P.STED_MOD, dict(polish=False), m, m); print("sted ok", {k: round(v, 3) for k, v in st.items()})
p = P.STEDPipeline(m, 1.0, "max", False); f = cv2.imread(boost.FILES[30])
for _ in range(4): o = p.process(f)
print(p.status); cv2.imwrite(f'{R}/artifacts/ab/sted_sample.jpg', np.hstack([f, o]))

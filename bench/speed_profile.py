"""Where does the time go per frame (snapshot)? MediaPipe landmarks / gaze judge (look-away gate) / paste."""
import os, sys, json, time, numpy as np, cv2
sys.argv = sys.argv[:1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import eyelock_ours as O
from eye_snapshot import EyeSnap
D = "logs/stress_test"; S = json.load(open(f"{D}/segments.json")); cap = cv2.VideoCapture(f"{D}/raw.mp4"); F = []
while len(F) < 400:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
L = EyeSnap(O.LANDMARKER); L.calibrate(F[:90]); fr = F[100:400]
t0 = time.time(); [L.T.landmarks(f) for f in fr]; t_mp = (time.time() - t0) / len(fr) * 1000
t0 = time.time(); [L.judge(f) for f in fr[::3]]; t_j = (time.time() - t0) / len(fr[::3]) * 1000
L2 = EyeSnap(O.LANDMARKER, away_deg=0); L2.calibrate(F[:90]); t0 = time.time(); [L2.process(f) for f in fr]; t_noj = (time.time() - t0) / len(fr) * 1000
t0 = time.time(); [L.process(f) for f in fr]; t_all = (time.time() - t0) / len(fr) * 1000
print(f"MediaPipe {t_mp:.0f} ms | judge {t_j:.0f} ms per call (every 3rd frame = {t_j/3:.0f} ms/frame) | snapshot w/o gate {t_noj:.0f} ms | full {t_all:.0f} ms/frame | load {os.getloadavg()[0]:.1f}")

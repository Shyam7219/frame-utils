"""Hybrid: our AI model fixes ONLY the up-down gaze (lines of text), then iris-lock slides the real iris for side-to-side (words).
Up-down is where moving real pixels fails (the lids hide the iris top/bottom); side-to-side is where real pixels win."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import eyelock_ours as O
from iris_lock import IrisLock


class HybridLock:
    def __init__(self, axes=(1.0, 0.0), **lock_kw):
        self.model = O.Pipeline(); self.model.axes = np.array(axes, np.float32)   # (pitch, yaw): model corrects pitch only
        kw = dict(gain_y=0.0, lids=False); kw.update(lock_kw); self.lock = IrisLock(O.LANDMARKER, **kw); self.status = "init"

    def calibrate(self, frames): return self.lock.calibrate([self.model.process(f) for f in frames])

    def process(self, bgr):
        out = self.lock.process(self.model.process(bgr)); self.status = f"{self.model.status}|{self.lock.status}"; return out

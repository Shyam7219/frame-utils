"""Pilot hooks for BOTH trainers (proto/r13_flow/train_flow.py, proto/r14_resynth/train_resynth.py). Idempotent; NOT applied yet.

Adds (all default OFF -> behaviour and RNG stream identical to today):
  XP_PFX=dr,ut   XP_P=0.15   new paired/labelled source(s): own sampling share (like SJ_P), never swamp Columbia/EOTT
  D_ONLY=ca                  discriminator/probe-only source: never drawn by batch() (no generator pairs), but allowed in cam_pairs
                             even though it is estimator-labelled (LOOKS); head tolerance for those people = D_HEAD_TOL (default 12)
Loading new prefixes needs no change: npz layout is the same (<grp>_jpg/_y); attach the dataset and glob it via PILOT_GLOB.
  python train/pilot/apply_trainer_patch.py
"""
import os, sys
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = [f"{R}/proto/r13_flow/train_flow.py", f"{R}/proto/r14_resynth/train_resynth.py"]
EDITS = [
    # 1) load pilot npz files (any prefix) when PILOT_GLOB is set
    ('+ (sorted(_g.glob("/kaggle/input/**/sx_*.npz", recursive=True)) if E("USE_SX", "0") else []))',
     '+ (sorted(_g.glob("/kaggle/input/**/sx_*.npz", recursive=True)) if E("USE_SX", "0") else [])\n'
     '                              + sum([sorted(_g.glob(f"/kaggle/input/**/{x}", recursive=True)) for x in os.environ.get("PILOT_GLOB", "").split(",") if x], []))'),
    # 2) split XP (extra share) and D_ONLY people out of the generator pools
    ('NSJ = [p for p in TRAIN if p not in _sjs]; SJ_P = float(os.environ.get("SJ_P", "0.25"))',
     'NSJ = [p for p in TRAIN if p not in _sjs]; SJ_P = float(os.environ.get("SJ_P", "0.25"))\n'
     '    XP_PFX = tuple(x for x in os.environ.get("XP_PFX", "").split(",") if x); DONLY = tuple(x for x in os.environ.get("D_ONLY", "").split(",") if x)   # pilot: new-source share / D-only sources\n'
     '    XP = [p for p in OTH if XP_PFX and p.startswith(XP_PFX)]; _xo = set(XP) | {p for p in TRAIN if DONLY and p.startswith(DONLY)}; XP_P = float(os.environ.get("XP_P", "0.15"))\n'
     '    if _xo: OTH = [p for p in OTH if p not in _xo]; NSJ = [p for p in NSJ if p not in _xo]'),
    # 3) sampling branch for XP
    ('                elif aug and SJ and random.random() < SJ_P: p = random.choice(SJ)',
     '                elif aug and SJ and random.random() < SJ_P: p = random.choice(SJ)\n'
     '                elif aug and XP and random.random() < XP_P: p = random.choice(XP)'),
    # 4) fallback never draws D-only people (NSJ == TRAIN when nothing is split out -> same RNG use)
    ('else: p = random.choice(NSJ if (aug and SJ and pids is TRAIN) else pids)',
     'else: p = random.choice(NSJ if (aug and (SJ or _xo) and pids is TRAIN) else pids)'),
    # 5) cam_pairs: D-only people allowed despite estimator labels, wider head tolerance
    ('        if Y.shape[1] < 4 or p.startswith(LOOKS): return []',
     '        _do = bool(DONLY) and p.startswith(DONLY)\n'
     '        if Y.shape[1] < 4 or (p.startswith(LOOKS) and not _do): return []'),
    ('            if hd[k] < HEAD_TOL: out_.append((int(r), int(O_[k]))); used[k] = True',
     '            if hd[k] < (math.radians(float(os.environ.get("D_HEAD_TOL", "12"))) if _do else HEAD_TOL): out_.append((int(r), int(O_[k]))); used[k] = True'),
]
for f in FILES:
    s = open(f).read(); n = 0
    if "XP_PFX" in s: print("already patched", f); continue
    for a, b in EDITS:
        if s.count(a) != 1: print("ANCHOR NOT UNIQUE/FOUND -> abort", f, repr(a[:70])); sys.exit(1)
        s = s.replace(a, b); n += 1
    open(f, "w").write(s); print("patched", f, n, "edits")

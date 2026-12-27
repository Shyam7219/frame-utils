"""End-to-end CPU dry run of the WHOLE Kaggle trainer (data loading, batches, losses, validation, log + checkpoint saving)
on tiny local data, ~2 min. Catches crashes the model-only smoke test cannot.  usage: .venv/bin/python train/dryrun_inner.py '{"EYE_W":1,...}'"""
import os, sys, json, shutil, glob, numpy as np, h5py
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.environ.get("DRY", "/tmp/eyelock_dry"); shutil.rmtree(D, ignore_errors=True)
T, W, INP = f"{D}/temp", f"{D}/working", f"{D}/input"; [os.makedirs(x) for x in (T, W, f"{INP}/cg", f"{INP}/me", f"{INP}/gz")]
os.symlink(f"{R}/benchdata/STED-gaze", f"{T}/STED-gaze"); os.symlink(f"{R}/benchdata/sfm_face_coordinates.npy", f"{T}/sfm.npy")
for x in ("MPIIFaceGaze.zip", "sup.h5"): open(f"{T}/{x}", "w").close()
os.makedirs(f"{T}/MPIIFaceGaze"); os.symlink(f"{R}/benchdata/sted_weights/206865.pt", f"{T}/sted.pt")
f = h5py.File(f"{R}/train/mpii_twoeye_256x64.h5", "r"); ppl = ["p00", "p01", "p02", "p13", "p14"]
np.savez(f"{T}/patches.npz", **{f"{p}_x": f[p]["pixels"][:300] for p in ppl}, **{f"{p}_y": f[p]["labels"][:300] for p in ppl})
for c in sorted(glob.glob(f"{R}/data_raw/columbia/columbia_*.npz"))[:2]: os.symlink(c, f"{INP}/cg/{os.path.basename(c)}")
for c in sorted(glob.glob(f"{R}/data_raw/eott/eott_*.npz"))[:2]: os.symlink(c, f"{INP}/cg/{os.path.basename(c)}")
os.symlink(f"{R}/data_raw/gi4e/gi4e_all.npz", f"{INP}/cg/gi4e_all.npz")
os.symlink(f"{R}/models_ours/mf5_acc1.pt", f"{INP}/cg/init_twoeye.pt")
for c in sorted(glob.glob(f"{R}/data_raw/saccadejs/sj/sj_*.npz"))[:1]: os.symlink(c, f"{INP}/cg/{os.path.basename(c)}")
for c in sorted(glob.glob(f"{R}/data_raw/saccadejs/sj/sx_*.npz"))[:1]: os.symlink(c, f"{INP}/cg/{os.path.basename(c)}")
os.symlink(f"{R}/train/kaggle_mydots_3/mydots.npz", f"{INP}/me/mydots.npz"); os.symlink(f"{R}/train/outputs/gaze/gaze_best.pt", f"{INP}/gz/gaze_best.pt")
src = open(f"{R}/train/kaggle_twoeye/inner_twoeye.py").read()
env = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
for a, b in (('sh("pip -q install lpips gdown h5py")', 'pass'), ('W = "/kaggle/working"; T = "/kaggle/temp"', f'W = "{W}"; T = "{T}"'), ('STATE = "/kaggle/temp/state.pt"', f'STATE = "{T}/state.pt"'),
             ('"/kaggle/input/', f'"{INP}/'), ('"/kaggle/temp/DONE"', f'"{T}/DONE"'), (".cuda(non_blocking=True)", ""), (".cuda()", ""), ('device="cuda"', 'device="cpu"'),
             ("it % 500 == 0", "it % 3 == 0"), ("it % 5000 == 0", "it % 6 == 0"), ("for _ in range(8): vm", "for _ in range(1): vm"),
             ('torch.autocast("cuda", dtype=torch.float16)', 'torch.autocast("cpu", enabled=False)'), ("torch.cuda.amp.GradScaler()", "torch.cuda.amp.GradScaler(enabled=False)")):
    assert a in src, a; src = src.replace(a, b)
src = src.replace('HOURS = float(os.environ.get("HOURS", "5.0"))', 'HOURS = 0.02')   # ~70 s of steps (enough for one validation pass on a busy CPU)
os.environ.update({k: str(v) for k, v in env.items()}, BS="4", GN_IT="3", CHUNK_MIN="999")
os.environ.setdefault("RUN", "dry")
exec(compile(src, "inner_twoeye.py", "exec"), {"__name__": "__main__"})
outs = sorted(os.listdir(W)); print("DRYRUN OK, outputs:", outs); assert any(o.endswith("_best.pt") for o in outs) and any(o.endswith("_log.json") for o in outs)

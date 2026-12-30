"""In-kernel scoring (BRAIN.md SPEED rule 1): after training ends, score the best ckpt INSIDE the same Kaggle session -> score.json.

Opt-in: generate the driver with SCORE_AFTER=1 (proto/r13_flow/make_driver2.py or proto/r14_resynth/make_driver2.py). Default 0 = the
driver is byte-for-byte the old one. The training kernel must ALSO attach the eval datasets of that account:
    eyelock-eval-bundle (bench code, judges, MPII p11-p14, sjtest)      -> held-out gaze (scorecard, sted judge)
    eyelock-columbia + eyelock-eott (already on every training kernel)  -> detector pools
(EXTRA_DS=...,eyelock-eval-bundle). gaze_best.pt comes from eyelock-gazenet (always attached).

What it writes, cfg dir /kaggle/working/cfg{k}/score.json (rewritten after every step, so a timeout still leaves partial numbers):
  gaze[set] = sted absolute error to the camera (deg) mean + person-bootstrap 95% CI, same metric as the unified cards
              (sets: SCORE_SETS, default mpii,sj40; SCORE_PER frames per person, default 60)
  detect    = person-disjoint 5-fold ResNet18 detector, raw + meet codec AUC [CI] (bench/unified/detect.py, DET_FAST=1:
              candidate only, no cues/native/temporal; optional C1 identity control with SCORE_IDENT=1)
  detect_heldout = the same out-of-fold predictions restricted to people the generator never trained on
              (MPII p11-p14 always; Columbia ids %5==0 only when CX_P>0, the trainer's CX_VAL hold-out). EOTT is always trained on.
Not covered: sj89 (SaccadeJS sh* people) exist only as training-format eye patches, no full frames -> no sted/detector protocol yet.
Fail-soft: every exception lands in score.json["error*"]; training outputs are never touched.
usage (driver): python score_after.py CKPT CFG_DIR GPU      env: SCORE_CODE=<dir with code overlay>, SCORE_CX_P, SCORE_* knobs
"""
import os, sys, json, glob, shutil, subprocess, time, traceback, hashlib

OVERLAY = ["proto/score_after.py", "bench/unified/adapters.py", "bench/unified/scorecard.py", "bench/unified/detect.py",
           "bench/unified/core.py", "bench/unified/pastefix.py",
           "proto/r13_flow/train_flow.py", "proto/r14_resynth/train_resynth.py"]
PF_KEYS = ("PIPE_FIX", "PASTE_MODE", "PASTE_FEATHER", "PASTE_DILATE", "PASTE_DIFF")   # bench/unified/pastefix.py flags
PIPS = ("onnxruntime-gpu", "h5py", "scikit-image", "mediapipe>=0.10.30,<1")


def driver_block(repo, envs):
    """Python source appended to a generated driver when SCORE_AFTER=1: write the code overlay, pip once, score cfg0/cfg1 in parallel."""
    code = {r: open(os.path.join(repo, r)).read() for r in OVERLAY}
    cxp = [str(e.get("CX_P", "")) for e in envs]
    pfx = [{k: str(e[k]) for k in PF_KEYS if k in e} for e in envs]   # pipeline-fix flags (#7/#8) of each cfg -> its scoring env
    return f'''
# ---- in-kernel scoring (proto/score_after.py, SCORE_AFTER=1) ----
try:
    import glob as _gl, json as _js
    _CODE = {code!r}; _CXP = {cxp!r}; _PFX = {pfx!r}; _B = "/kaggle/temp/score_code"
    for _r, _t in _CODE.items():
        _p = os.path.join(_B, _r); os.makedirs(os.path.dirname(_p), exist_ok=True); open(_p, "w").write(_t)
    for _pk in {PIPS!r}:
        _q = subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pk], capture_output=True, text=True); print("[score] pip", _pk, _q.returncode, flush=True)
    def _score(k):
        d = f"/kaggle/working/cfg{{k}}"; b = sorted(_gl.glob(d + "/*_best.pt"))
        if not b: _js.dump(dict(error="no *_best.pt in " + d), open(d + "/score.json", "w")); return
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k), SCORE_CODE=_B, SCORE_CX_P=_CXP[k], **_PFX[k])
        try: subprocess.run([sys.executable, _B + "/proto/score_after.py", b[0], d, str(k)], env=env, timeout=int(os.environ.get("SCORE_MAX_MIN", "45")) * 60)
        except Exception as e: print(f"[score] cfg{{k}} stopped: {{e}}", flush=True)
    _T = [threading.Thread(target=_score, args=(k,)) for k in (0, 1)]; [t.start() for t in _T]; [t.join() for t in _T]
    print("[score] finished", flush=True)
except Exception as _e:
    print("[score] block failed (training outputs untouched):", _e, flush=True)
'''


def _auc(y, p):
    import numpy as np
    from scipy.stats import rankdata
    y, p = np.asarray(y), np.asarray(p); k = ~np.isnan(p); y, p = y[k], p[k]; n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _boot(y, p, pid, nb=1000):
    import numpy as np
    y, p, pid = map(np.asarray, (y, p, pid)); U = np.unique(pid); ix = {u: np.where(pid == u)[0] for u in U}; rs = np.random.RandomState(0); B = []
    for _ in range(nb):
        I = np.concatenate([ix[u] for u in rs.choice(U, len(U))]); a = _auc(y[I], p[I])
        if a == a: B.append(a)
    return dict(auc=round(_auc(y, p), 3), lo=round(float(np.percentile(B, 2.5)), 3) if B else None,
                hi=round(float(np.percentile(B, 97.5)), 3) if B else None, n=int(len(y)), people=int(len(U)))


def heldout(pid, cx_p):
    """People the generator never trained on: MPII p11-p14 (LAB + VAL); Columbia CX_VAL (id %5 == 0) only when the trainer had CX_P > 0."""
    if pid in ("p11", "p12", "p13", "p14"): return True
    if pid.startswith("col") and cx_p > 0:
        try: return int(pid[3:]) % 5 == 0
        except ValueError: return False
    return False


def main():
    ckpt, d, gpu = sys.argv[1], sys.argv[2], sys.argv[3]; t0 = time.time(); S = dict(ckpt=os.path.basename(ckpt), gpu=gpu)
    dump = lambda: json.dump(S, open(os.path.join(d, "score.json"), "w"), indent=1, default=str)
    g = lambda pat: sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))
    try: cx_p = float(os.environ.get("SCORE_CX_P") or 0)
    except ValueError: cx_p = 0.0
    S["heldout_def"] = "mpii p11-p14" + (" + columbia id%5==0" if cx_p > 0 else " (columbia trained: CX_P=0)")
    try:
        sc = g("bench/unified/scorecard.py")
        if not sc: raise RuntimeError("eyelock-eval-bundle not attached (need it in EXTRA_DS for in-kernel scoring)")
        IN = sc[0].rsplit("/bench/", 1)[0]; root = f"/kaggle/temp/sroot{gpu}"; os.makedirs(root, exist_ok=True)
        for top in os.listdir(IN):
            if not os.path.exists(f"{root}/{top}"): (shutil.copytree if top in ("bench", "proto", "train") else os.symlink)(f"{IN}/{top}", f"{root}/{top}")
        CB = os.environ.get("SCORE_CODE", "")
        for r in OVERLAY:
            if CB and os.path.exists(f"{CB}/{r}"): os.makedirs(os.path.dirname(f"{root}/{r}"), exist_ok=True); shutil.copy(f"{CB}/{r}", f"{root}/{r}")
        gn = g("gaze_best.pt"); env = dict(os.environ, EYELOCK_ROOT=root, UNI_THREADS="2", UNI_GPU="1", **({"UNI_FLOW_GN": gn[0]} if gn else {}))
        name = "cand"; cand = f"{name}=flow:{ckpt}:gn"
    except Exception as e:
        S["error"] = f"setup: {e}"; S["trace"] = traceback.format_exc()[-1500:]; dump(); return
    # 1) held-out gaze: unified scorecard (sted judge = the number in every card)
    try:
        uo = os.path.join(d, "score_unified"); os.makedirs(uo, exist_ok=True); sets = os.environ.get("SCORE_SETS", "mpii,sj40")
        r = subprocess.run([sys.executable, f"{root}/bench/unified/scorecard.py", "run", "--cand", cand, "--sets", sets, "--per", os.environ.get("SCORE_PER", "60")],
                           env=dict(env, EYELOCK_OUT=uo), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=int(os.environ.get("SCORE_EVAL_MIN", "15")) * 60)
        open(os.path.join(uo, "run.log"), "w").write(r.stdout[-30000:])
        C = json.load(open(os.path.join(uo, f"{name}.card.json")))["sets"]; S["gaze"] = {}
        for s_ in sets.split(","):
            a = C.get(s_, {}).get("sted", {}).get("abs", {})
            S["gaze"][s_] = dict(mean=a.get("mean"), ci=a.get("ci_people"), before=a.get("before"))
        S["gaze_sec"] = round(time.time() - t0)
    except Exception as e:
        S["error_gaze"] = str(e)[-800:]
    dump()
    # 2) detector raw + meet, then the held-out-people restriction of the same out-of-fold predictions
    try:
        import numpy as np
        do = os.path.join(d, "score_detect"); os.makedirs(do, exist_ok=True); t1 = time.time()
        cands = (["ident=identity"] if os.environ.get("SCORE_IDENT", "0") == "1" else []) + [cand]
        r = subprocess.run([sys.executable, f"{root}/bench/unified/detect.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           env=dict(env, EYELOCK_OUT=do, DET_ROOT=root, DET_FAST="1", DET_CANDS=";".join(cands), DET_C1=os.environ.get("SCORE_IDENT", "0")),
                           timeout=int(os.environ.get("SCORE_DET_MIN", "25")) * 60)
        open(os.path.join(do, "run.log"), "w").write(r.stdout[-30000:]); S["detect_rc"] = r.returncode
        dj = os.path.join(do, "detect.json")
        if not os.path.exists(dj):   # detect.py died before writing (e.g. native crash): keep the cause IN score.json (fetch jobs copy json only)
            alt = sorted(glob.glob(os.path.join(d, "**", "detect.json"), recursive=True))
            if not alt: raise RuntimeError(f"detect.py rc={r.returncode}, no detect.json; log tail: " + r.stdout[-1500:])
            dj = alt[0]
        R = json.load(open(dj)); c = R.get(name, {})
        S["detect"] = dict(raw=c.get("all"), meet=c.get("meet"), per_src=c.get("per_src"), error=c.get("error"),
                           ident=(R.get("ident") or {}).get("meet"), C1=(R.get("C1_real_vs_identity_pipeline") or {}).get("meet"))
        H = {}
        for tag, f in (("raw", f"oof_{name}.npz"), ("meet", f"oof_{name}_meet.npz")):
            z = np.load(os.path.join(do, f), allow_pickle=True); k = np.array([heldout(str(p), cx_p) for p in z["pid"]])
            if k.sum() and len(set(z["y"][k])) == 2: H[tag] = _boot(z["y"][k], z["p"][k], z["pid"][k])
        S["detect_heldout"] = H; S["detect_sec"] = round(time.time() - t1)
    except Exception as e:
        S["error_detect"] = str(e)[-2000:]
    S["sec"] = round(time.time() - t0); dump(); print("[score]", json.dumps(S)[:1500], flush=True)


if __name__ == "__main__":
    main()

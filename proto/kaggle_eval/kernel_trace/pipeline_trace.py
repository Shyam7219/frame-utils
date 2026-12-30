"""PIPELINE TRACE: which identity sub-step makes our pipeline detectable? (C1 identity-through-pipeline = 0.81 raw / 0.72 meet.)

Same people, same REAL halves and same detector protocol as bench/unified/detect.py C0/C1 (ImageNet ResNet18, 5-fold person-disjoint,
JPEG q90, meet = 0.5x + q60, bootstrap-over-people CIs). REAL = the eye256 patch warped straight from the frame. OURS = the same
frame pushed through ONE variant of the live identity path, then re-warped exactly like REAL:
    patch = warp_e(full, We)  ->  paste(full, patch, We, mask, <variant>)  ->  warp_e(full_out, We)
Variants (identity content, so every difference is a pipeline cue):
    C0_real_vs_real              control, must be ~0.5
    C1_current                   core.paste_back as shipped: bilinear inverse warp, feathered mask, float -> uint8 TRUNCATION
    rt_linear_feather_rint       same but proper rounding (np.rint)          -> isolates the truncation bias (-0.5 level in the mask)
    rt_linear_hard_rint          bilinear, hard mask (a > 0.5), rint        -> resampling only, no feather
    rt_cubic_feather_rint        bicubic inverse warp, feather, rint
    rt_lanczos_feather_rint      Lanczos4 inverse warp, feather, rint
    fix8_aa_cubic_rint           pastefix PIPE_FIX=1: anti-aliased cubic input warp, cubic inverse warp, single rint quantisation
    fix8_feather2                same + PASTE_FEATHER=2 px
    fix7_eyeonly_identity_control  PASTE_MODE=eyeonly on identity content = no pixel changes (must equal C0)
    trunc_bias_only              no resampling at all: subtract 1 grey level with p=0.5 where the pasted alpha > 0.01
                                 (the expected effect of truncating blended floats) -> is the rounding alone detectable?
Only frame-sourced people (MPII p11-p14 + the user's shyam/stress set) are used: for patch-space sources (Columbia, EOTT) the identity
composite is exact (detect.gen adds +0.5 and rounds), so they carry no pipeline cue by construction.
Output: $EYELOCK_OUT/pipeline_trace.json  {variant: {raw: AUC[CI], meet: AUC[CI], n, people}} + verdict (worst sub-step, best fix).
Kaggle: proto/kaggle_eval/kernel_trace (GPU). Imports detect.py (GitHub main raw first, then the bundle copy) for pools()/run_detect().
"""
import os, sys, json, time, glob, urllib.request

KAG = os.path.exists("/kaggle/input")
os.environ.setdefault("EYELOCK_OUT", "/kaggle/working/trace" if KAG else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "logs", "pipeline_trace"))
os.makedirs(os.environ["EYELOCK_OUT"], exist_ok=True)
_here = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(_here, "detect.py")) and not KAG: sys.path.insert(0, _here)
else:
    cd = "/kaggle/working/trace_code"; os.makedirs(cd, exist_ok=True); f = os.path.join(cd, "detect.py")
    try: urllib.request.urlretrieve("https://raw.githubusercontent.com/Shyam7219/frame-utils/main/bench/unified/detect.py", f); print("detect.py from GitHub main", flush=True)
    except Exception as e:
        b = sorted(glob.glob("/kaggle/input/**/bench/unified/detect.py", recursive=True)) or sorted(glob.glob("/kaggle/input/**/eyelock-eval-code/detect.py", recursive=True))
        assert b, f"no detect.py (GitHub failed: {e})"; open(f, "w").write(open(b[0]).read()); print("detect.py from", b[0], flush=True)
    try: urllib.request.urlretrieve("https://raw.githubusercontent.com/Shyam7219/frame-utils/main/bench/unified/pastefix.py", os.path.join(cd, "pastefix.py"))
    except Exception as e: print("pastefix.py not fetched (fix variants will error):", e, flush=True)
    sys.path.insert(0, cd)
import detect as D   # builds the root, pools, detector; its main() does not run on import
import numpy as np, cv2

DS = D.DS
INTERP = dict(linear=cv2.INTER_LINEAR, cubic=cv2.INTER_CUBIC, lanczos=cv2.INTER_LANCZOS4)


def paste(img, patch, W, mask, interp="linear", hard=False, rnd=True):
    H, Wd = img.shape[:2]; Wi = np.linalg.inv(W)
    p = cv2.warpPerspective(patch.astype(np.float32), Wi, (Wd, H), flags=INTERP[interp])
    a = cv2.warpPerspective(mask, Wi, (Wd, H), flags=cv2.INTER_LINEAR)[..., None]
    if hard: a = (a > 0.5).astype(np.float32)
    o = img * (1 - a) + p * a
    return np.clip(np.rint(o), 0, 255).astype(np.uint8) if rnd else o.astype(np.uint8)


def trunc_only(img, W, mask, rs):
    H, Wd = img.shape[:2]; a = cv2.warpPerspective(mask, np.linalg.inv(W), (Wd, H), flags=cv2.INTER_LINEAR)
    m = (a > 0.01) & (rs.rand(H, Wd) < 0.5)
    o = img.astype(np.int16); o[m] -= 1; return np.clip(o, 0, 255).astype(np.uint8)


VARIANTS = {
    "C1_current": lambda f, pt, W, m, rs: D.paste_back(f, pt, W, m),
    "rt_linear_feather_rint": lambda f, pt, W, m, rs: paste(f, pt, W, m, "linear", False, True),
    "rt_linear_hard_rint": lambda f, pt, W, m, rs: paste(f, pt, W, m, "linear", True, True),
    "rt_cubic_feather_rint": lambda f, pt, W, m, rs: paste(f, pt, W, m, "cubic", False, True),
    "rt_lanczos_feather_rint": lambda f, pt, W, m, rs: paste(f, pt, W, m, "lanczos", False, True),
    "trunc_bias_only": lambda f, pt, W, m, rs: trunc_only(f, W, m, rs),
    # fixes #8 / #7 as shipped in bench/unified/pastefix.py (PIPE_FIX=1 / PASTE_MODE=eyeonly), identity content
    "fix8_aa_cubic_rint": lambda f, pt, W, m, rs: _pf().paste(f, _pf().warp_in(f, W, (256, 64), True), W, m, None, fix=True, mode="full", feather=0),
    "fix8_feather2": lambda f, pt, W, m, rs: _pf().paste(f, _pf().warp_in(f, W, (256, 64), True), W, m, None, fix=True, mode="full", feather=2),
    # eyeonly with identity content changes no pixel, so it must equal C0 exactly (control that out-of-mask pixels are untouched);
    # its real test is detect.py with a model (PIPE_FIX=1 PASTE_MODE=eyeonly DET_CANDS=...)
    "fix7_eyeonly_identity_control": lambda f, pt, W, m, rs: _pf().paste(f, (pti := _pf().warp_in(f, W, (256, 64), True)), W, m, pti, fix=True, mode="eyeonly"),
}


def _pf():
    import pastefix; return pastefix


def main():
    t0 = time.time(); P = D.pools(); real = [r for r in P["real"] if "s" in r]
    half = {}
    for r in real: half.setdefault(r["pid"], []).append(r)
    A_, B_ = [], []
    for pid, L in half.items():
        L = sorted(L, key=lambda r: D.h8("c" + r["id"])); A_ += L[0::2][:len(L) // 2]; B_ += L[1::2][:len(L) // 2]
    D.say(f"[trace] frame-sourced REAL {len(real)} -> halves {len(A_)}/{len(B_)}, people {len(half)} ({time.time() - t0:.0f}s)")
    y = [0] * len(A_) + [1] * len(B_); pid = [r["pid"] for r in A_ + B_]; src = [r["src"] for r in A_ + B_]; M = [r["mask"] for r in A_ + B_]
    XA = [D.jpg(r["img"]) for r in A_]; res = dict(meta=dict(people=len(half), n_real=len(A_), n_ours=len(B_), smoke=D.SMOKE, folds=D.NF, epochs=D.EP))
    out = os.path.join(D.OUT, "pipeline_trace.json")
    r0 = D.run_detect(XA + [D.jpg(r["img"]) for r in B_], y, pid, src, M, "trace_C0", cues=False)
    res["C0_real_vs_real"] = dict(raw=r0["all"], meet=r0["meet"]); json.dump(res, open(out, "w"), indent=1, default=str)
    for name, fn in VARIANTS.items():
        t1 = time.time(); rs = np.random.RandomState(0)
        try:
            XB = []
            for r in B_:
                d = DS.load(r["s"], r["e"]); We, mask = DS.eye_geom(d)[:2]; full = d["full"]
                XB.append(D.jpg(D.warp_e(fn(full, D.warp_e(full, We), We, mask, rs), We)))
            rr = D.run_detect(XA + XB, y, pid, src, M, "trace_" + name, cues=False)
            res[name] = dict(raw=rr["all"], meet=rr["meet"], per_src=rr.get("per_src"), sec=round(time.time() - t1))
        except Exception as ex:
            import traceback; D.say(f"!! {name}: {ex}\n{traceback.format_exc()[-1200:]}"); res[name] = dict(error=str(ex))
        json.dump(res, open(out, "w"), indent=1, default=str)
    ok = {k: v for k, v in res.items() if k in VARIANTS and "meet" in v and v["meet"].get("auc") == v["meet"].get("auc")}
    if ok:
        res["verdict"] = dict(worst_meet=max(ok, key=lambda k: ok[k]["meet"]["auc"]), best_meet=min(ok, key=lambda k: ok[k]["meet"]["auc"]),
                              meet_auc={k: ok[k]["meet"]["auc"] for k in ok}, raw_auc={k: ok[k]["raw"]["auc"] for k in ok})
    res["sec"] = round(time.time() - t0); json.dump(res, open(out, "w"), indent=1, default=str); D.say(f"[trace] done -> {out}: {res.get('verdict')}")


if __name__ == "__main__":
    main()

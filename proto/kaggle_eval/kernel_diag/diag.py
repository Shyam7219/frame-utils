"""PRIORITY DIAG: why does full-res remap not reduce the sharpness cue? H1 fr path used? H2 magnification blur vs flow Jacobian? H3 blur where flow~0 (gain/res/bilinear smear)?
Reuses detect.py setup (copied next to this file by the job). Eval only, no training, no judge2. Output $EYELOCK_OUT/diag.json"""
import os, sys, json, glob
os.environ.setdefault("DET_NATIVE", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect as D
import numpy as np, cv2
import adapters as AD
N = int(os.environ.get("DIAG_N", "200"))

def lapvar(g, k=9):
    l = cv2.Laplacian(g, cv2.CV_32F); return cv2.boxFilter(l * l, -1, (k, k))

def main():
    P = D.pools(); oin = [o for o in P["ours_in"] if "s" in o]; rs = np.random.RandomState(0); idx = rs.permutation(len(oin))[:N]; items = [oin[i] for i in idx]
    D.say(f"diag items {len(items)} of frame-sourced {len(oin)}; srcs " + str({s: sum(o['src'] == s for o in items) for s in ('col', 'eott', 'mpii', 'shyam')}))
    ck = sorted(glob.glob("/kaggle/input/**/flow_cx3_best.pt", recursive=True))[0]
    spec = f"flow:{ck}:gn"; A = AD.make("p=" + spec); Af = AD.make("f=frflow:" + ck + ":gn"); D.calibrate(A, P); D.calibrate(Af, P)
    res = dict(n=len(items)); h1, h2, h3 = [], [], []; cc = D.CMASK
    for k, it in enumerate(items):
        try:
            d = D.DS.load(it["s"], it["e"]); We = D.DS.eye_geom(d)[0]; real = D.warp_e(d["full"], We)
            op = D.gen(A, it); fl = A.fields_np["flow"].copy(); of = D.gen(Af, it)
            if op is None or of is None: continue
            h1.append(dict(src=it["src"], fr_vs_patch=float(np.abs(of.astype(np.float32) - op).mean()), patch_vs_real=float(np.abs(op.astype(np.float32) - real).mean()), fr_vs_real=float(np.abs(of.astype(np.float32) - real).mean()),
                           flow_px=float(np.abs(fl).mean()), fr_has_edit_full=hasattr(Af, "edit_full")))
            fx, fy = fl[0], fl[1]; dxx = np.gradient(fx, axis=1); dyy = np.gradient(fy, axis=0); dxy = np.gradient(fx, axis=0); dyx = np.gradient(fy, axis=1)
            det = (1 + dxx) * (1 + dyy) - dxy * dyx   # <1: source stretched (magnification); >1: compressed
            gi = cv2.cvtColor(real, cv2.COLOR_RGB2GRAY).astype(np.float32); sl = {}
            for nm, o in (("patch", op), ("fr", of)):
                go = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).astype(np.float32); sl[nm] = np.log((lapvar(go) + 1) / (lapvar(gi) + 1))
            core = cc > 0.85
            if core.sum() < 50: continue
            for nm in ("patch", "fr"):
                s_ = sl[nm][core]; dt = det[core]; fm = np.hypot(fx, fy)[core]
                c = float(np.corrcoef(dt, s_)[0, 1]) if dt.std() > 1e-6 and s_.std() > 1e-6 else float("nan")
                h2.append(dict(path=nm, corr_det_sharploss=c, sharp_in_stretch=float(s_[dt < 0.97].mean()) if (dt < 0.97).sum() > 10 else None, sharp_in_compress=float(s_[dt > 1.03].mean()) if (dt > 1.03).sum() > 10 else None,
                               sharp_flow_lt02=float(s_[fm < 0.2].mean()) if (fm < 0.2).sum() > 10 else None, sharp_flow_gt1=float(s_[fm > 1.0].mean()) if (fm > 1.0).sum() > 10 else None, sharp_all=float(s_.mean()), frac_stretch=float((dt < 0.97).mean())))
            f = A.fields_np; h3.append(dict(gain_dev=float(np.abs(f["gain"][0][core] - 1).mean()), res_abs=float(np.abs(f["res"][:, core]).mean()), mask_mean=float(f["mask"][0][core].mean())))
        except Exception as ex:
            import traceback; D.say(f"!! item {k}: {ex}\n{traceback.format_exc()[-400:]}")
    m = lambda L, key: float(np.nanmean([x[key] for x in L if x.get(key) is not None])) if any(x.get(key) is not None for x in L) else None
    res["H1"] = {k: m(h1, k) for k in ("fr_vs_patch", "patch_vs_real", "fr_vs_real", "flow_px")}; res["H1"]["n"] = len(h1); res["H1"]["fr_path_used"] = bool(h1 and m(h1, "fr_vs_patch") > 0.05)
    for nm in ("patch", "fr"):
        L = [x for x in h2 if x["path"] == nm]; res["H2_" + nm] = {k: m(L, k) for k in L[0] if k != "path"} if L else None; res["H2_" + nm + "_n"] = len(L)
    res["H3_fields"] = {k: m(h3, k) for k in ("gain_dev", "res_abs", "mask_mean")}
    res["bysrc_H1"] = {s: m([x for x in h1 if x["src"] == s], "fr_vs_patch") for s in ("col", "eott", "mpii", "shyam")}
    json.dump(res, open(os.path.join(D.OUT, "diag.json"), "w"), indent=1); D.say(json.dumps(res)[:1500])

main()

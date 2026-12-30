"""Unified EyeLock scorecard: one harness, every candidate design plugged in through an adapter (see adapters.py).

  run      : .venv/bin/python bench/unified/scorecard.py run --cand NAME=KIND[:ARG] [--sets mpii,shyam,video,stress,sj40]
                 [--pids p11,p12,p13,p14] [--per 100]          -> logs/unified/<NAME>__<set>.json (rows) + <NAME>.card.json
  summary  : .venv/bin/python bench/unified/scorecard.py card NAME [...]       -> prints / rewrites the card(s)
  compare  : .venv/bin/python bench/unified/scorecard.py compare A B          -> paired differences + CIs, logs/unified/cmp_A__B.json
Env: UNI_THREADS (default 2). Input-side work is cached in logs/unified/cache/ (first run of a set is slower).
"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from core import *

try:   # opt-in pipeline fixes #7/#8 (bench/unified/pastefix.py)
    import pastefix as _PFX
except Exception:
    _PFX = None
if "warp_in" not in globals():   # older core.py (e.g. an eval bundle): legacy behaviour unless a pastefix flag is set
    _pb_legacy = paste_back
    def warp_in(full, W, size=(256, 64)):
        return _PFX.warp_in(full, W, size) if (_PFX is not None and _PFX.flags()["fix"]) else cv2.warpPerspective(full, W, size)
    def paste_back(img, patch, W, mask, src=None):
        return _PFX.paste(img, patch, W, mask, src) if (_PFX is not None and _PFX.active()) else _pb_legacy(img, patch, W, mask)
import datasets as DS, adapters as AD

EYEWIN = (slice(150, 300), slice(100, 412))   # eye window of the 512 crop (proto/geowarp/step2_eval flicker metric)


def run_set(A, set_name, kw, limit=0):
    C = DS.build_cache(set_name, **kw); S, E = C["samples"], C["entries"]; rows = []
    if A.space == "crop512" or getattr(A, "wants_calib", False):   # per-user calibration from real camera-look frames (never test frames)
        cal = []
        # the video clip has no camera-look frames of its own: it is the same session as the shyam crops, so calibrate on those
        CS, CE = (S, E) if set_name != "video" else (lambda c: (c["samples"], c["entries"]))(DS.build_cache("shyam"))
        for s in CS:
            if s["kind"] != "calib" or CE.get(s["id"]) is None: continue
            E_s = CE[s["id"]]; d = DS.load(s, E_s)
            if A.space == "crop512":
                c = DS.crop_of(d)
                if c is not None: cal.append((c, dict(id=s["id"], set=set_name, pid=s["pid"], lmk=E_s["lmk512"])))
            else:   # eye256: the patch + the camera target in its frame, exactly as test frames are given
                We, _, tgt_e, _ = DS.eye_geom(d)
                cal.append((cv2.warpPerspective(d["full"], We, (256, 64)), dict(id=s["id"], set=set_name, pid=s["pid"], target=tgt_e, gt=None, seq=None, t=0.0, lmk=None)))
        A.calibrate(set_name, cal)
    A.reset(); seq = None; prev = None; t0 = time.time()
    for s in S:
        if s["kind"] != "test": continue
        if limit and len(rows) >= limit: break
        e = E.get(s["id"])
        if e is None: continue
        if s.get("seq") != seq: A.reset(); seq = s.get("seq"); prev = None
        d = DS.load(s, e); We, mask, tgt_e, gt_e = DS.eye_geom(d); crop = DS.crop_of(d)
        meta = dict(id=s["id"], set=set_name, pid=s["pid"], gt=gt_e, seq=s.get("seq"), t=s.get("t", 0.0), lmk=e["lmk512"])
        tt = time.perf_counter()
        if A.space == "eye256":
            eyes = warp_in(d["full"], We); meta["target"] = tgt_e
            eo = A.edit(eyes, meta); full_out = paste_back(d["full"], eo, We, mask, eyes)
            crop_out = cv2.warpPerspective(full_out, d["Wc"], (512, 512)) if (set_name in DS.CROP_JUDGED) else None
        else:
            meta["target"] = np.zeros(2)
            if crop is None: continue
            co = A.edit(crop, meta); crop_out = co
            full_out = co if set_name == "shyam" else paste_changed(d["full"], crop, co, d["Wc"])
        ms = (time.perf_counter() - tt) * 1000
        J = DS.read_judges(set_name, full_out, crop_out, d)
        r = dict(id=s["id"], pid=s["pid"], seq=s.get("seq"), ks12=s.get("ks12"), gt=None if d.get("gt") is None else np.asarray(d["gt"]).tolist(),
                 judge_in={k: v.tolist() for k, v in e["judge_in"].items()}, judge_out={k: v.tolist() for k, v in J.items()},
                 look_in=e["look_in"], look_out=look_stats(cv2.warpPerspective(full_out, We, (256, 64)), mask), ms_edit=round(ms, 1),
                 est=None if getattr(A, "last_est", None) is None else np.asarray(A.last_est).tolist())
        if crop is not None and set_name in ("video", "stress"):
            ci, co_ = crop[EYEWIN].astype(np.float32), (crop_out if crop_out is not None else crop)[EYEWIN].astype(np.float32)
            if prev is not None: r["dpix_in"], r["dpix_out"] = float(np.abs(ci - prev[0]).mean()), float(np.abs(co_ - prev[1]).mean())
            prev = (ci, co_)
        rows.append(r)
    print(f"  {A.name} on {set_name}: {len(rows)} frames, {time.time() - t0:.0f}s", flush=True)
    return rows


# ---------------------------------------------------------------- summary
def refs(set_name, kw):
    """Per person and judge: median reading on REAL camera-look frames, leave-one-out floor, camera floor vs truth, look stats."""
    ref_set = "shyam" if set_name == "video" else set_name
    if ref_set == "sj40": return None
    C = DS.build_cache(ref_set, **(kw if ref_set == set_name else {})); S, E = C["samples"], C["entries"]; R = {}
    for s in S:
        if s["kind"] != "ref" or E.get(s["id"]) is None: continue
        R.setdefault(s["pid"], []).append(E[s["id"]])
    out = {}
    for pid, L in R.items():
        o = {}
        for j in L[0]["judge_in"]:
            X = np.array([e["judge_in"][j] for e in L]); med = np.median(X, 0)
            loo = [ang(X[i], np.median(np.delete(X, i, 0), 0)) for i in range(len(X))]
            o[j] = dict(median=med, loo=float(np.mean(loo)), X=X, gt=[e["gt"] for e in L])
        o["look"] = np.nanmedian(np.array([e["look_in"] for e in L]), 0); o["n"] = len(L)
        out["shyam" if set_name == "video" else pid] = o
    return out


def l2cs_cal(set_name, kw):
    """MPII only: least-squares affine map raw L2CS reading -> true gaze, fitted on UNEDITED frames (input side only)."""
    C = DS.build_cache(set_name, **kw); X, Y = [], []
    for s in C["samples"]:
        e = C["entries"].get(s["id"])
        if e is None or e["gt"] is None: continue
        X.append(e["judge_in"]["l2cs"]); Y.append(e["gt"])
    X, Y = np.array(X), np.array(Y); A = np.c_[X, np.ones(len(X))]; M, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return lambda x: np.c_[np.atleast_2d(x), np.ones(len(np.atleast_2d(x)))] @ M


def summarise(rows, set_name, kw):
    if not rows: return {}
    pid = np.array([r["pid"] for r in rows]); RF = refs(set_name, kw); out = dict(n=len(rows), people=len(set(pid.tolist())))
    cal = l2cs_cal(set_name, kw) if set_name == "mpii" else None
    gt = np.array([r["gt"] for r in rows], float) if rows[0]["gt"] is not None else None
    ks = np.array([bool(r.get("ks12")) for r in rows])
    for j in rows[0]["judge_out"]:
        o = np.array([r["judge_out"][j] for r in rows]); i = np.array([r["judge_in"][j] for r in rows])
        if j == "l2cs" and cal is not None: o, i = cal(o), cal(i)
        J = {}
        if set_name in ("mpii", "sj40"):   # absolute: distance to (0,0) = the camera in the face-normalised frame
            ea = np.array([ang(x, [0, 0]) for x in o]); eb = np.array([ang(x, [0, 0]) for x in i])
            J["abs"] = dict(mean=round(float(ea.mean()), 2), median=round(float(np.median(ea)), 2), ci_frames=np.round(boot_ci(ea), 2).tolist(),
                            ci_people=np.round(boot_ci(ea, pid), 2).tolist(), before=round(float(eb.mean()), 2),
                            per_person={p: round(float(ea[pid == p].mean()), 2) for p in sorted(set(pid.tolist()))} if out["people"] <= 8 else None)
            if gt is not None:
                J["abs"]["floor_all_frames_vs_truth"] = round(float(np.mean([ang(a, b) for a, b in zip(i, gt)])), 2)
                J["decomp_abs"] = decompose(o, gt, pid)
        if RF is not None:   # relative: distance to the SAME person's real camera-look median (cancels per-person judge bias)
            rp = "shyam" if set_name == "video" else None
            med = np.array([RF[rp or p][j]["median"] for p in pid]);
            if j == "l2cs" and cal is not None: med = np.array([cal(RF[rp or p][j]["median"])[0] for p in pid])
            er = np.array([ang(x, m) for x, m in zip(o, med)]); eb = np.array([ang(x, m) for x, m in zip(i, med)])
            floor = float(np.mean([RF[rp or p][j]["loo"] for p in sorted(set(pid.tolist()))]))
            J["rel"] = dict(mean=round(float(er.mean()), 2), median=round(float(np.median(er)), 2), ci_frames=np.round(boot_ci(er), 2).tolist(),
                            ci_people=np.round(boot_ci(er, pid), 2).tolist() if out["people"] > 1 else None, before=round(float(eb.mean()), 2),
                            floor_loo=round(floor, 2), ratio_to_floor=round(float(er.mean() / floor), 2),
                            remaining=round(float((er.mean() - floor) / max(eb.mean() - floor, 1e-6)), 3),
                            below_floor_flag=bool(er.mean() < floor),
                            per_person={p: round(float(er[pid == p].mean()), 2) for p in sorted(set(pid.tolist()))} if out["people"] <= 8 else None)
            if ks.any(): J["rel"]["ks12_median"] = round(float(np.median(er[ks])), 2); J["rel"]["ks12_mean"] = round(float(er[ks].mean()), 2)
            J["decomp_rel"] = decompose(o - med, gt if gt is not None else i - med, pid)
            if set_name == "mpii":
                fl = [ang(x if j != "l2cs" else cal(x)[0], g) for p in RF for x, g in zip(RF[p][j]["X"], RF[p][j]["gt"])]
                J["rel"]["floor_camlook_vs_truth"] = round(float(np.mean(fl)), 2)
        J["leak_vs_judge_in"] = slopes(o, i)
        if gt is not None: J["leak_vs_truth"] = slopes(o, gt)
        J["bias_mean_out"] = o.mean(0).round(2).tolist()
        if any(r.get("seq") for r in rows):   # temporal
            T = {}
            for sq in sorted({r["seq"] for r in rows if r.get("seq")}):
                k = np.where(np.array([r.get("seq") == sq for r in rows]))[0]
                jit = lambda X: float(np.median(np.linalg.norm(np.diff(X[k], axis=0), axis=1)))
                T[sq] = dict(jitter_in=round(jit(i), 2), jitter_out=round(jit(o), 2))
            J["temporal_judge_jitter"] = T
        out[j] = J
    L_in, L_out = np.array([r["look_in"] for r in rows], float), np.array([r["look_out"] for r in rows], float)
    look = {n: dict(out_over_in=round(float(np.nanmedian(L_out[:, k] / L_in[:, k])), 3)) for k, n in enumerate(LOOK_NAMES)}
    if RF is not None:
        for k, n in enumerate(LOOK_NAMES):
            rr = [L_out[m, k] / RF["shyam" if set_name == "video" else p]["look"][k] for m, p in enumerate(pid)]
            look[n]["out_over_real_camlook"] = round(float(np.nanmedian(rr)), 3)
            look[n]["in_over_real_camlook"] = round(float(np.nanmedian([L_in[m, k] / RF["shyam" if set_name == "video" else p]["look"][k] for m, p in enumerate(pid)])), 3)
    out["look"] = look
    if any("dpix_out" in r for r in rows):
        T = {}
        for sq in sorted({r["seq"] for r in rows if r.get("seq")}):
            R_ = [r for r in rows if r.get("seq") == sq and "dpix_out" in r]
            T[sq] = dict(eye_change_per_frame_in=round(float(np.mean([r["dpix_in"] for r in R_])), 2), eye_change_per_frame_out=round(float(np.mean([r["dpix_out"] for r in R_])), 2))
        out["temporal_flicker"] = T
    out["ms_edit_median"] = round(float(np.median([r["ms_edit"] for r in rows])), 1)
    if rows[0].get("est") is not None and gt is not None:   # ST-ED family: is the encoder's own gaze estimate alive?
        est = np.array([r["est"] for r in rows]); out["encoder_estimate"] = dict(sd=est.std(0).round(2).tolist(), note="eye-normalised frame, deg")
    return out


def kwfor(set_name, a):
    return dict(pids=tuple(a.pids.split(",")), per=a.per) if set_name == "mpii" else (dict(nclip=a.nclip) if set_name == "stress" else {})


def card(name, a):
    C = dict(name=name, sets={})
    for set_name in a.sets.split(","):
        f = os.path.join(OUTD, f"{name}__{set_name}.json")
        if os.path.exists(f): C["sets"][set_name] = summarise(json.load(open(f)), set_name, kwfor(set_name, a))
    json.dump(jsonable(C), open(os.path.join(OUTD, f"{name}.card.json"), "w"), indent=1); return C


def compare(A, B, a):
    out = {}
    for set_name in a.sets.split(","):
        fa, fb = (os.path.join(OUTD, f"{n}__{set_name}.json") for n in (A, B))
        if not (os.path.exists(fa) and os.path.exists(fb)): continue
        ra = {r["id"]: r for r in json.load(open(fa))}; rb = {r["id"]: r for r in json.load(open(fb))}; ids = [k for k in ra if k in rb]
        kw = kwfor(set_name, a); RF = refs(set_name, kw); cal = l2cs_cal(set_name, kw) if set_name == "mpii" else (lambda x: np.atleast_2d(x))
        pid = np.array([ra[k]["pid"] for k in ids]); O = {}
        for j in ra[ids[0]]["judge_out"]:
            f = (lambda x: cal(x)[0]) if (j == "l2cs" and set_name == "mpii") else (lambda x: np.asarray(x))
            for mode in ("abs", "rel"):
                if mode == "abs" and set_name not in ("mpii", "sj40"): continue
                if mode == "rel" and RF is None: continue
                def err(r):
                    tgt = [0, 0] if mode == "abs" else (f(RF["shyam" if set_name == "video" else r["pid"]][j]["median"]))
                    return ang(f(r["judge_out"][j]), tgt)
                d = np.array([err(rb[k]) - err(ra[k]) for k in ids])
                se_f = d.std(ddof=1) / np.sqrt(len(d))
                pm = np.array([d[pid == p].mean() for p in sorted(set(pid.tolist()))])
                O[f"{j}_{mode}"] = dict(n=len(d), people=len(pm), mean_B_minus_A=round(float(d.mean()), 3), ci_frames=np.round(boot_ci(d), 3).tolist(),
                                       ci_people=np.round(boot_ci(d, pid), 3).tolist() if len(pm) > 1 else None,
                                       mde_frames_80pct=round(float(2.8 * se_f), 2),
                                       mde_people_80pct=round(float(2.8 * pm.std(ddof=1) / np.sqrt(len(pm))), 2) if len(pm) > 2 else None,
                                       per_person=np.round(pm, 2).tolist() if len(pm) <= 8 else None)
        out[set_name] = O
    json.dump(jsonable(out), open(os.path.join(OUTD, f"cmp_{A}__{B}.json"), "w"), indent=1); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("names", nargs="*")
    ap.add_argument("--cand", action="append", default=[]); ap.add_argument("--sets", default="mpii,shyam,video,stress,sj40")
    ap.add_argument("--pids", default="p11,p12,p13,p14"); ap.add_argument("--per", type=int, default=100); ap.add_argument("--nclip", type=int, default=45); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "run":
        for spec in a.cand:
            A = AD.make(spec)
            for set_name in a.sets.split(","):
                if (A.space == "crop512" or getattr(A, "wants_calib", False)) and set_name == "sj40": continue   # no per-user camera-look frames for calibration
                rows = run_set(A, set_name, kwfor(set_name, a), a.limit)
                json.dump(jsonable(rows), open(os.path.join(OUTD, f"{A.name}__{set_name}.json"), "w"))
            print(json.dumps(jsonable(card(A.name, a)), indent=1)[:6000])
    elif a.cmd == "card":
        for n in a.names: print(json.dumps(jsonable(card(n, a)), indent=1))
    elif a.cmd == "compare":
        print(json.dumps(jsonable(compare(a.names[0], a.names[1], a)), indent=1))

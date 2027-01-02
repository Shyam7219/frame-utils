"""Shyam-only evaluation (personal model, 31 Dec goal: in a Meet call nobody can notice anything). Called by proto/score_after.py
when SCORE_SHYAM=1; standalone:  python bench/unified/shyam_eval.py CKPT OUT_DIR   (env EYELOCK_ROOT = root with benchdata judges).

Data: the RAW personal sessions (dataset eyelock-shyam-personal, bench/personal_record.py) of the held-out sessions SP_EVAL_SESS
(default 20261230-2308 + 20261231-1401 = build_personal's spev split: never trained on, never used for checkpoint selection).
Full-frame live path per frame: MediaPipe -> PnP (K: f = 640/tan40, the Mac camera convention of the stress set) -> eye256 warp ->
candidate (flow:<ckpt>:gn, target = the camera) -> paste_back (honours PIPE_FIX / PASTE_MODE) -> judges on the full frame.

  gaze       READ frames (he reads the screen; truth = he should appear to look into the camera):
             abs = angle(judge_out, camera) ; rel = angle(judge_out, mean judge reading on his REAL camera-look frames of the same
             sessions) -> cancels the judge's person bias. Two held-out judges: sted (ST-ED R50) and eth (ETH-XGaze R18); never the
             training estimator. before = same on the unedited frames. 95% CI = bootstrap over 10-s time blocks.
  detect     Shyam-only detector: REAL = his real camera-look eye patches vs OURS = edited reading frames (re-warped from the
             composited full frame, so paste seams count). ImageNet ResNet18, 5-fold by 10-s time block, fixed epochs; raw + meet
             codec (0.5x area -> JPEG q60 -> back, as detect.py). Target <= 0.55.
  reading    reading detector: OURS(read frames) vs OURS(cam frames) = can anyone tell from the OUTPUT that he was reading?
             Target ~0.5.
  temporal   longest consecutive reading run (<= 60 frames): eth judge step size in/out (out < in = reading saccades hidden),
             jitter_excess_std, eye-patch pixel flicker ratio out/in.
Fail-soft: every part writes its own error key.
"""
import os, sys, json, glob, math, re, time, zipfile, hashlib, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from core import *
import datasets as DS
import scorecard as SC   # warp_in / paste_back incl. pastefix shims
import adapters as AD

CAMK, READK = ("cam", "head_cam"), ("read",)
h8 = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def sessions():
    want = [x for x in os.environ.get("SP_EVAL_SESS", "20261230-2308,20261231-1401").split(",") if x]
    roots = [os.environ["SP_RAW"]] if os.environ.get("SP_RAW") else ["/kaggle/input"]
    L = [l for r in roots for l in glob.glob(f"{r}/**/labels.jsonl", recursive=True)]
    if not any(re.search(r"(20\d{6}-\d{4})", l) and re.search(r"(20\d{6}-\d{4})", l).group(1) in want for l in L):
        # raw sessions not present as dirs (other datasets' labels.jsonl do not count): <sess>.zip from eyelock-personal-npz (spev_raw) or the raw set
        for z in sorted(glob.glob("/kaggle/input/**/2026*.zip", recursive=True)):
            if os.path.basename(z)[:-4] in want:
                d = f"/kaggle/temp/sp_eval_raw/{os.path.basename(z)[:-4]}"
                if not os.path.exists(d): zipfile.ZipFile(z).extractall(d)
        L += glob.glob("/kaggle/temp/sp_eval_raw/**/labels.jsonl", recursive=True)
    S = {}
    for l in sorted(L):
        m = re.search(r"(20\d{6}-\d{4})", l)
        if m and m.group(1) in want and m.group(1) not in S: S[m.group(1)] = os.path.dirname(l)
    return S


def jpg90(x): return cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1)[:, :, ::-1]


def meet(x):
    s = cv2.resize(x, (128, 32), interpolation=cv2.INTER_AREA)
    s = cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(s, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 1)[:, :, ::-1]
    return cv2.resize(s, (256, 64), interpolation=cv2.INTER_CUBIC)


def auc(y, p):
    from scipy.stats import rankdata
    y, p = np.asarray(y), np.asarray(p); k = ~np.isnan(p); y, p = y[k], p[k]; n1 = y.sum(); n0 = len(y) - n1
    return float("nan") if n1 == 0 or n0 == 0 else float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(vals_or_y, p=None, blk=None, nb=1000, stat="mean"):
    rs = np.random.RandomState(0); blk = np.asarray(blk); U = np.unique(blk); ix = {u: np.where(blk == u)[0] for u in U}; B = []
    f = (lambda I: float(np.mean(np.asarray(vals_or_y)[I]))) if stat == "mean" else (lambda I: auc(np.asarray(vals_or_y)[I], np.asarray(p)[I]))
    for _ in range(nb):
        I = np.concatenate([ix[u] for u in rs.choice(U, len(U))]); v = f(I)
        if v == v: B.append(v)
    c = f(np.arange(len(blk)))
    return dict(value=round(c, 3), lo=round(float(np.percentile(B, 2.5)), 3) if B else None, hi=round(float(np.percentile(B, 97.5)), 3) if B else None,
                n=int(len(blk)), blocks=int(len(U)))


def detector_cv(X, y, blk, EP):
    import torch, torchvision, torch.nn as nn, torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
    mu = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); sd = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
    prep = lambda xb: (F.interpolate(torch.from_numpy(np.ascontiguousarray(xb)).to(dev).permute(0, 3, 1, 2).float() / 255, size=(128, 512), mode="bilinear", align_corners=False) - mu) / sd
    fo = np.array([h8(b) % 5 for b in blk]); P = np.full(len(y), np.nan)
    for k in range(5):
        tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
        if len(te) == 0 or len(set(y[tr])) < 2: continue
        try: net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        except Exception: net = torchvision.models.resnet18()
        net.fc = nn.Linear(512, 1); net = net.to(dev); bs = 64; opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
        rs = np.random.RandomState(k); net.train()
        for ep in range(EP):
            perm = rs.permutation(tr)
            for b in range(0, len(tr) - bs // 4, bs):
                I = perm[b:b + bs]; xb = prep(X[I]); yb = torch.from_numpy(y[I].astype(np.float32)).to(dev)
                if rs.rand() < 0.5: xb = xb.flip(3)
                xb = torch.roll(xb, (int(rs.randint(-4, 5)), int(rs.randint(-8, 9))), (2, 3)) * float(1 + rs.uniform(-.1, .1)) + float(rs.uniform(-.1, .1))
                loss = F.binary_cross_entropy_with_logits(net(xb)[:, 0], yb); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): P[te] = np.concatenate([torch.sigmoid(net(prep(X[te[b:b + 128]]))[:, 0]).cpu().numpy() for b in range(0, len(te), 128)])
        del net
    return P


def select(items, N):
    """(read sample, cam sample, longest consecutive read run <= 60). Same rule as train/personal/build_personal.py spev_raw export;
    a builder-exported subset carries r['sel'] (list of 'read'/'cam'/'run') and is used as is, so every account scores the same frames."""
    if any("sel" in x for x in items):
        return [[x for x in items if k in x.get("sel", [])] for k in ("read", "cam", "run")]
    pick = lambda L, n: [L[i] for i in np.linspace(0, len(L) - 1, min(n, len(L))).astype(int)] if L else []
    RS = {x["sess"] for x in items if x["kind"] in READK}   # cam only from sessions with read frames (else session/lighting shortcut)
    RD = pick([x for x in items if x["kind"] in READK], N); CM = pick([x for x in items if x["kind"] in CAMK and x["sess"] in RS], N)
    runs, cur = [], []   # frames saved ~15 fps: dt < 0.15 s = consecutive
    for x in sorted([x for x in items if x["kind"] in READK], key=lambda z: (z["sess"], z["t"])):
        if cur and (x["sess"] != cur[-1]["sess"] or x["t"] - cur[-1]["t"] > 0.15): runs.append(cur); cur = []
        cur.append(x)
    if cur: runs.append(cur)
    return RD, CM, (max(runs, key=len)[:60] if runs else [])


def run(ckpt, od):
    os.makedirs(od, exist_ok=True); R = dict(ckpt=os.path.basename(ckpt)); t0 = time.time()
    N = int(os.environ.get("SCORE_SHYAM_N", "160")); EP = int(os.environ.get("SCORE_SHYAM_EP", "6"))
    S = sessions(); R["sessions"] = sorted(S)
    if not S: R["error"] = "no held-out personal session found (attach eyelock-shyam-personal)"; return R
    items = []
    for sess, d in sorted(S.items()):
        for r in (json.loads(l) for l in open(f"{d}/labels.jsonl")): items.append(dict(sess=sess, path=f"{d}/frames/{r['f']}", t=float(r["t"]), seg=int(r["seg"]), kind=r["kind"], f=r["f"], **({"sel": r["sel"]} if "sel" in r else {})))
    RD, CM, RUN = select(items, N)
    R["subset"] = "spev_raw (builder pre-selected)" if any("sel" in x for x in items) else "full session"
    A = AD.FlowTorch("cand", f"{ckpt}:gn")

    def proc(x, judge=True):
        im = cv2.imread(x["path"])
        if im is None: return None
        full = np.ascontiguousarray(im[:, :, ::-1]); H, Wd = full.shape[:2]; p = DS.lmk(full)
        if p is None: return None
        K = DS.Kf(Wd, H, (Wd / 2) / math.tan(math.radians(40))); rv, tv = DS.pnp(p, K)
        if rv is None: return None
        d = dict(full=full, rv=rv, tv=tv, K=K); We, mask, tgt_e, _ = DS.eye_geom(d)
        eyes = SC.warp_in(full, We); A.reset(); eo = A.edit(eyes, dict(target=tgt_e, id=x["f"], set="shyam", pid="shyam", gt=None, seq=None, t=x["t"], lmk=None))
        out = SC.paste_back(full, eo, We, mask, eyes)
        o = dict(x=x, p_in=jpg90(SC.warp_in(full, We)), p_out=jpg90(SC.warp_in(out, We)))
        if judge:
            o["j_in"] = dict(sted=judge_sted(full, rv, tv, K), eth=judge_eth(full, rv, tv, K))
            o["j_out"] = dict(sted=judge_sted(out, rv, tv, K), eth=judge_eth(out, rv, tv, K))
        return o
    blk = lambda o: o["x"]["sess"] + ":" + str(int(o["x"]["t"] // 10))
    try:
        PR = [o for o in (proc(x) for x in RD) if o]; PC = [o for o in (proc(x) for x in CM) if o]
        R["frames"] = dict(read=len(PR), cam=len(PC), read_sampled=len(RD), cam_sampled=len(CM)); R["proc_sec"] = round(time.time() - t0)
    except Exception as e:
        R["error"] = "processing: " + str(e)[-600:]; R["trace"] = traceback.format_exc()[-1200:]; return R
    # 1) gaze on reading frames
    try:
        G = {}
        for j in ("sted", "eth"):
            ref = np.mean([o["j_in"][j] for o in PC], 0) if PC else np.zeros(2)
            b = [blk(o) for o in PR]; g = {}
            for side in ("in", "out"):
                g[f"abs_{side}"] = boot([ang(o[f"j_{side}"][j], np.zeros(2)) for o in PR], blk=b)
                g[f"rel_{side}"] = boot([ang(o[f"j_{side}"][j], ref) for o in PR], blk=b)
            g["cam_real_ref_deg"] = np.round(ref, 2).tolist()
            g["cam_real_spread_deg"] = round(float(np.mean([ang(o["j_in"][j], ref) for o in PC])), 2) if PC else None   # floor: real camera looks vs their mean
            G[j] = g
        R["gaze"] = G
    except Exception as e:
        R["error_gaze"] = str(e)[-600:]
    # 2) detectors (Shyam-only + reading)
    try:
        n = min(len(PR), len(PC)); rr, cc = PR[:n], PC[:n]; D = {}
        for tag, pos, neg in (("shyam_detector", [o["p_in"] for o in cc], [o["p_out"] for o in rr]),      # real cam vs edited read
                              ("reading_detector", [o["p_out"] for o in cc], [o["p_out"] for o in rr])):  # edited cam vs edited read
            X = np.stack(pos + neg); y = np.r_[np.ones(n), np.zeros(n)]; b = np.array([blk(o) for o in cc] + [blk(o) for o in rr])
            D[tag] = {}
            for mode, Xm in (("raw", X), ("meet", np.stack([meet(x) for x in X]))):
                P = detector_cv(Xm, y, b, EP); D[tag][mode] = boot(y, P, blk=b, stat="auc")
        D["target"] = "shyam_detector meet <= 0.55, reading_detector ~0.5"; R["detect"] = D
    except Exception as e:
        R["error_detect"] = str(e)[-800:]; R["trace_detect"] = traceback.format_exc()[-1200:]
    # 3) temporal on the longest consecutive reading run
    try:
        PT = [o for o in (proc(x) for x in RUN) if o]
        if len(PT) >= 5:
            I = np.array([o["j_in"]["eth"] for o in PT]); O = np.array([o["j_out"]["eth"] for o in PT])
            ex = np.linalg.norm(np.diff(O, axis=0) - np.diff(I, axis=0), axis=1)
            di = np.mean([np.abs(PT[k]["p_in"].astype(np.float32) - PT[k - 1]["p_in"]).mean() for k in range(1, len(PT))])
            do = np.mean([np.abs(PT[k]["p_out"].astype(np.float32) - PT[k - 1]["p_out"]).mean() for k in range(1, len(PT))])
            R["temporal"] = dict(frames=len(PT), session=PT[0]["x"]["sess"], t0=PT[0]["x"]["t"],
                                 eth_step_in_median=round(float(np.median(np.linalg.norm(np.diff(I, axis=0), axis=1))), 3),
                                 eth_step_out_median=round(float(np.median(np.linalg.norm(np.diff(O, axis=0), axis=1))), 3),
                                 jitter_excess_std=round(float(ex.std()), 3), pixel_flicker_ratio=round(float(do / max(di, 1e-6)), 3),
                                 note="out step < in step = reading saccades hidden; flicker ratio ~1 or below = no added flicker")
        else: R["temporal"] = dict(error=f"reading run too short ({len(PT)})")
    except Exception as e:
        R["error_temporal"] = str(e)[-600:]
    try:   # visual check sheet (Kaggle output only)
        rows = [np.concatenate([o["p_in"], o["p_out"]], 1) for o in PR[::max(1, len(PR) // 8)][:8]]
        if rows: cv2.imwrite(os.path.join(od, "sheet_read_in_out.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    except Exception: pass
    R["sec"] = round(time.time() - t0); return R


if __name__ == "__main__":
    r = run(sys.argv[1], sys.argv[2]); json.dump(r, open(os.path.join(sys.argv[2], "shyam.json"), "w"), indent=1, default=str); print(json.dumps(r, default=str)[:3000])

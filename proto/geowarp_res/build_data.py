# GeoWarp + residual: data builder. Everything is expressed in the GazeNeRF-normalised 512 crop (GeoWarp's native space),
# cut to a fixed two-eye window WIN = rows 144..272, cols 128..384 (128x256). Per sample we store:
#   src  = the real input eye window                     (uint8 RGB)
#   geo  = GeoWarp output window                         (uint8 RGB)   <- the net's output starts exactly here
#   flow = GeoWarp backward field minus identity, feathered exactly like common.apply (float16 px, 512 space)
#   gate = where the net may act: GeoWarp's moved region dilated 7 px and blurred (uint8 0..255)
#   tgt  = target window, lmask = where the target is defined (uint8 0/255)
# Sources (kind):
#   0 "lp"  LivePortrait teacher (train/kaggle_lp_pairs/output/out/lp_pairs.npz, 294 kept pairs). Inputs are the 512 crops of
#           logs/lp_src_upload/lp_src.npz (sessions data_raw/mydots_mac*, NOT the reading_dots test video). The LP target is a FAZE
#           256x64 patch; it is mapped back into the 512 crop with the stored homography M (target512(x) = patch(M x)); lmask = footprint.
#   1 "ss"  self-supervised round trip on REAL camera-look frames c of the same sessions: x = GeoWarp(c, iris moved AWAY by a random
#           reading-like shift d), G = GeoWarp(x, iris back to c's own eye-local position), target = c (exact, real pixels).
#   test    the 12 dots1 frames of logs/lp_truth/crops.npz (GeoWarp's benchmark), with the full_ref user.json calibration, for the
#           judge evaluation only (never used for training or checkpoint selection).
# Judge2 is never called here: common.judge2 is replaced by a function that raises. (Judge1 is not called either.)
# NOTE (leak, inherited): lp_pairs.py kept a pair only if judge2 agreed (KEEP_J2=4). Training on these pairs therefore makes judge2
# a weaker held-out judge. The builder records it; the report discusses it.
# usage: .venv/bin/python proto/geowarp_res/build_data.py [--limit N] [--k 3]
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "geowarp"))
import common as GW
from common import *          # numpy as np, cv2, landmarks, observe, apply, warp_eye, load_truth, KS, R


def _forbidden(*a, **k): raise RuntimeError("judge2 must never be used in the GeoWarp-residual data/training path")


GW.judge2 = _forbidden; GW.judge1 = _forbidden
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--k", type=int, default=3)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=f"{R}/logs/geowarp_res/data.npz")
A = ap.parse_args(); rng = np.random.default_rng(A.seed)
OUTD = os.path.dirname(A.out); os.makedirs(OUTD, exist_ok=True)
Y0, Y1, X0, X1 = 144, 272, 128, 384
win = lambda a: np.ascontiguousarray(a[Y0:Y1, X0:X1])
U = json.load(open(f"{R}/logs/geowarp/user.json"))


def geowarp_full(rgb, obs, targets, user):
    """GeoWarp output (exactly common.apply) + the feathered backward displacement field and gate, both full 512."""
    out = apply(rgb, obs, targets, user)
    flow = np.zeros(rgb.shape[:2] + (2,), np.float32); gate = np.zeros(rgb.shape[:2], np.float32)
    for e, ob in enumerate(obs):
        SX, SY, inv, kind, (xa, ya, xb, yb) = warp_eye(rgb, ob, ob.c, targets[e], user, e)
        mv = (np.abs(SX - np.arange(xa, xb)[None]) + np.abs(SY - np.arange(ya, yb)[:, None]) > 0.02) | inv
        mk = cv2.GaussianBlur(cv2.dilate(mv.astype(np.float32), np.ones((3, 3))), (0, 0), 1.2)
        fx = (SX - np.arange(xa, xb)[None]) * mk; fy = (SY - np.arange(ya, yb)[:, None]) * mk
        ya_, yb_, xa_, xb_ = max(ya, 0), min(yb, 512), max(xa, 0), min(xb, 512)
        sl = (slice(ya_ - ya, yb_ - ya), slice(xa_ - xa, xb_ - xa))
        flow[ya_:yb_, xa_:xb_, 0] += fx[sl]; flow[ya_:yb_, xa_:xb_, 1] += fy[sl]
        gate[ya_:yb_, xa_:xb_] = np.maximum(gate[ya_:yb_, xa_:xb_], (mv | (mk > 0.01))[sl].astype(np.float32))
    gate = cv2.GaussianBlur(cv2.dilate(gate, np.ones((15, 15))), (0, 0), 2.0)
    return out, flow, gate


def in_window(obs):
    for ob in obs:
        if ob.up[:, 1].min() - 0.55 * ob.s < Y0 + 2 or ob.lo[:, 1].max() + 0.35 * ob.s > Y1 - 2: return False
        if ob.p0[0] - 6 < X0 or ob.p1[0] + 6 > X1: return False
    return True


# ---------------- per-session calibration (exactly GeoWarp's protocol: median eye-local iris on camera-look frames) ----------------
Z = np.load(f"{R}/logs/lp_src_upload/lp_src.npz", allow_pickle=True)
crops, Ms, CAM, SES = Z["crop"], Z["M"], Z["cam"], Z["ses"]
dec = lambda b: cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), 1), cv2.COLOR_BGR2RGB)
res = json.load(open(f"{R}/train/kaggle_lp_pairs/output/out/result.json"))["frames"]
kept = {}                                             # lp_src index -> (session, index inside lp<ses>_*)
for s in (0, 1):
    ii = [f["i"] for f in res if f["keep"] and f["ses"] == s]
    for n, i in enumerate(ii): kept[i] = (s, n)
LPZ = np.load(f"{R}/train/kaggle_lp_pairs/output/out/lp_pairs.npz", allow_pickle=True)
t0 = time.time(); log = {"sessions": {}, "dropped": [], "align_mae": []}
users, cache = {}, {}
for s in (0, 1):
    cam = [i for i in range(len(SES)) if SES[i] == s and CAM[i]]
    if A.limit: cam = cam[:max(12, A.limit // 2)]
    P_ = {i: landmarks(dec(crops[i])) for i in cam}; cam = [i for i in cam if P_[i] is not None]
    o0 = {i: observe(dec(crops[i]), P_[i]) for i in cam}
    rho = [float(np.median([o0[i][e].r for i in cam if o0[i][e].n >= 12])) for e in range(2)]
    u = dict(U); u.update(rho=rho, rho_rot=[1.76 * r for r in rho], method="ref", b_u=1.0, b_l=0.0)
    obs = {i: observe(dec(crops[i]), P_[i], rho, "ref") for i in cam}
    u["c_local"] = np.median(np.array([[o.to_local(o.c) for o in obs[i]] for i in cam]), 0).tolist()
    users[s] = u; cache.update({i: (P_[i], obs[i]) for i in cam})
    log["sessions"][s] = dict(camera_frames=len(cam), rho=np.round(rho, 2).tolist(), c_local=np.round(u["c_local"], 4).tolist())
    print("session", s, log["sessions"][s], round(time.time() - t0), "s", flush=True)

rows = []


def add(kind, ses, idx, src, geo, flow, gate, tgt, lmask, extra=None):
    rows.append(dict(kind=kind, ses=ses, idx=idx, src=win(src), geo=win(geo), flow=win(flow).astype(np.float16),
                     gate=(win(gate).clip(0, 1) * 255).astype(np.uint8), tgt=win(tgt), lmask=win(lmask), extra=extra or {}))


# ---------------- (1) LivePortrait teacher pairs ----------------
lp_idx = sorted(kept)[: A.limit or None]
for n, i in enumerate(lp_idx):
    s, k = kept[i]; real = dec(crops[i]); p = landmarks(real)
    if p is None: log["dropped"].append([int(i), "no landmarks"]); continue
    obs = observe(real, p, users[s]["rho"], "ref")
    if not in_window(obs): log["dropped"].append([int(i), "eye outside window"]); continue
    tg = [ob.to_img(users[s]["c_local"][e]) for e, ob in enumerate(obs)]
    geo, flow, gate = geowarp_full(real, obs, tg, users[s])
    M = Ms[i]; patch_t = dec(LPZ[f"lp{s}_tjpg"][k]); patch_a = dec(LPZ[f"lp{s}_jpg"][k])
    # alignment self-check: our FAZE patch of the real crop must equal the stored LP input patch (JPEG noise only)
    mae = float(np.abs(cv2.warpPerspective(real, M, (256, 64)).astype(np.float32) - patch_a.astype(np.float32)).mean())
    log["align_mae"].append(mae)
    if mae > 6: log["dropped"].append([int(i), f"misaligned {mae:.1f}"]); continue
    t512 = cv2.warpPerspective(patch_t, M, (512, 512), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC)
    fp = cv2.erode(cv2.warpPerspective(np.full((64, 256), 255, np.uint8), M, (512, 512), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST), np.ones((5, 5)))
    tgt = np.where(fp[..., None] > 0, t512, real)
    shift = [float(np.linalg.norm(np.asarray(tg[e]) - obs[e].c)) for e in range(2)]
    add(0, s, int(i), real, geo, flow, gate, tgt, fp, dict(shift_px=shift))
    if n % 25 == 0: print("lp", n, "/", len(lp_idx), round(time.time() - t0), "s", flush=True)

# ---------------- (2) self-supervised round trips on real camera-look frames ----------------
for i, (p, obs_c) in list(cache.items()):
    s = int(SES[i]); c_img = dec(crops[i])
    if not in_window(obs_c): continue
    for r in range(A.k):
        d = np.array([rng.uniform(-3.5, 3.5), rng.uniform(-1.0, 3.5)])          # 512 px; reading = mostly lower screen -> iris down
        x = apply(c_img, obs_c, [ob.c + d for ob in obs_c], users[s])           # GeoWarp moves the real camera look AWAY
        px = landmarks(x)
        if px is None: continue
        obs_x = observe(x, px, users[s]["rho"], "ref")
        back = [obs_x[e].to_img(obs_c[e].to_local(obs_c[e].c)) for e in range(2)]  # bring it back to c's OWN iris position
        geo, flow, gate = geowarp_full(x, obs_x, back, users[s])
        add(1, s, int(i), x, geo, flow, gate, c_img, np.full((512, 512), 255, np.uint8), dict(d=d.round(2).tolist()))
print("pairs", sum(r["kind"] == 0 for r in rows), "lp,", sum(r["kind"] == 1 for r in rows), "self-sup", round(time.time() - t0), "s", flush=True)

# ---------------- test: GeoWarp benchmark frames (judges at eval only) ----------------
T, img = load_truth(); C = np.load(f"{R}/logs/geowarp/obs_cache.npz"); Pt = C["P"]
ut = dict(U); ut.update(b_u=1.0, b_l=0.0, method="ref")
cam_t = [i for i in range(len(T["seg"])) if T["seg"][i].startswith("camera")]
ut["c_local"] = np.median(np.array([[o.to_local(o.c) for o in observe(img(i), Pt[i], U["rho"], "ref")] for i in cam_t]), 0).tolist()
pick = [i for i, (sg, k) in enumerate(zip(T["seg"], T["dot"])) if sg == "dots1" and k in KS]
test = []
for i in pick:
    rgb = img(i); obs = observe(rgb, Pt[i], ut["rho"], "ref"); tg = [ob.to_img(ut["c_local"][e]) for e, ob in enumerate(obs)]
    geo, flow, gate = geowarp_full(rgb, obs, tg, ut)
    test.append(dict(i=i, ok=in_window(obs), src=win(rgb), geo=win(geo), flow=win(flow).astype(np.float16), gate=(win(gate).clip(0, 1) * 255).astype(np.uint8),
                     geo512=cv2.imencode(".png", cv2.cvtColor(geo, cv2.COLOR_RGB2BGR))[1].tobytes()))

# split: per session, the last 15% of LP frames (time order) and the self-sup samples of the last 15% camera frames -> val
split = np.zeros(len(rows), np.int8)
for s in (0, 1):
    for kind in (0, 1):
        ids = sorted({r["idx"] for r in rows if r["ses"] == s and r["kind"] == kind}); cut = ids[int(len(ids) * 0.85):] if len(ids) > 3 else []
        for j, r in enumerate(rows):
            if r["ses"] == s and r["kind"] == kind and r["idx"] in cut: split[j] = 1
st = lambda k: np.stack([r[k] for r in rows])
np.savez_compressed(A.out, src=st("src"), geo=st("geo"), flow=st("flow"), gate=st("gate"), tgt=st("tgt"), lmask=st("lmask"),
                    kind=np.array([r["kind"] for r in rows], np.int8), ses=np.array([r["ses"] for r in rows], np.int8),
                    idx=np.array([r["idx"] for r in rows]), split=split, window=np.array([Y0, Y1, X0, X1]),
                    test_i=np.array([t["i"] for t in test]), test_ok=np.array([t["ok"] for t in test]), test_src=np.stack([t["src"] for t in test]),
                    test_geo=np.stack([t["geo"] for t in test]), test_flow=np.stack([t["flow"] for t in test]), test_gate=np.stack([t["gate"] for t in test]),
                    test_geo512=np.array([t["geo512"] for t in test], dtype=object))
d = lambda a, b, m: float((np.abs(a.astype(np.float32) - b.astype(np.float32)) * (m[..., None] > 0)).sum() / max((m > 0).sum() * 3, 1))
for kind, name in ((0, "lp"), (1, "ss")):
    J = [j for j, r in enumerate(rows) if r["kind"] == kind]
    if not J: continue
    eye = lambda r: (r["gate"] > 20) & (r["lmask"] > 0)
    log[f"{name}_n"] = len(J); log[f"{name}_n_val"] = int(split[J].sum())
    log[f"{name}_L1_src_vs_tgt_eye"] = round(float(np.mean([d(rows[j]["src"], rows[j]["tgt"], eye(rows[j])) for j in J])), 3)
    log[f"{name}_L1_geo_vs_tgt_eye"] = round(float(np.mean([d(rows[j]["geo"], rows[j]["tgt"], eye(rows[j])) for j in J])), 3)
log["align_mae_median"] = round(float(np.median(log["align_mae"])), 2) if log["align_mae"] else None; del log["align_mae"]
log["test_frames_in_window"] = int(sum(t["ok"] for t in test)); log["minutes"] = round((time.time() - t0) / 60, 1)
log["judge2_note"] = "lp_pairs were filtered by judge2 (KEEP_J2=4) upstream on Kaggle; no judge is called in this builder."
json.dump(log, open(f"{OUTD}/data_build.json", "w"), indent=1); print("DONE", json.dumps(log), flush=True)

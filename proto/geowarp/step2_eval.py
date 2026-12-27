# Step 2: pure geometric GeoWarp (no network) on (a) the 12 dots1 frames of lp_truth.py and (b) the 60-frame clip of lp_video.py.
# Same scoring as LivePortrait: judge1/judge2 error vs the median of the REAL camera-look frames; flicker = eye change per frame
# and judge2 jitter. Neither judge is used by GeoWarp (LP used judge1 as its solver target).
# usage: .venv/bin/python proto/geowarp/step2_eval.py
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

T, img = load_truth(); N = len(T["frame"]); seg = T["seg"]
C = np.load(f"{OUT}/obs_cache.npz"); P = C["P"]; g1, g2 = C["g1"], C["g2"]
U = json.load(open(f"{OUT}/user.json")); c1, c2 = np.array(U["c1"]), np.array(U["c2"])
cam = [i for i in range(N) if seg[i].startswith("camera")]
pick = [i for i, (s, k) in enumerate(zip(T["seg"], T["dot"])) if s == "dots1" and k in KS]


def make_user(method, b_u=1.0, b_l=0.0, segs=("camera", "camera2", "camera3"), **kw):
    u = dict(U); u["b_u"], u["b_l"] = b_u, b_l; u.update(kw)
    ii = [i for i in cam if seg[i] in segs]
    loc = np.array([[o.to_local(o.c) for o in observe(img(i), P[i], U["rho"], method)] for i in ii])
    u["c_local"] = np.median(loc, 0); u["method"] = method
    if kw.get("head_term"):
        # personal target map: camera-look iris (eye-local px) vs head pose (deg), x<-yaw, y<-pitch, fitted on camera frames
        Hd = np.degrees(T["head"][ii]); u["h0"] = Hd.mean(0); S_ = np.array([[o.s for o in observe(img(i), P[i], U["rho"], method)] for i in ii])
        G = []
        for e in range(2):
            px = (loc[:, e] - u["c_local"][e]) * S_[:, e:e + 1]
            gx = np.polyfit(Hd[:, 1] - u["h0"][1], px[:, 0], 1)[0]; gy = np.polyfit(Hd[:, 0] - u["h0"][0], px[:, 1], 1)[0]
            G.append([gx, gy])
        u["G"] = np.array(G); print("head term px/deg [yaw->x, pitch->y]", u["G"].round(3), flush=True)
    return u


def run_frame(rgb, p, u, lids=True, fill=True, stats=None, glint=None, head=None):
    t0 = time.perf_counter(); obs = observe(rgb, p, u["rho"], u["method"])
    if "G" in u and head is not None:
        dh = np.degrees(head) - u["h0"]
        tg = [ob.to_img(np.asarray(u["c_local"][e]) + np.array([u["G"][e][0] * dh[1], u["G"][e][1] * dh[0]]) / ob.s) for e, ob in enumerate(obs)]
    else:
        tg = [ob.to_img(u["c_local"][e]) for e, ob in enumerate(obs)]
    t1 = time.perf_counter(); out = apply(rgb, obs, tg, u, lids, fill, stats, glint); t2 = time.perf_counter()
    return out, obs, tg, (t1 - t0) * 1000, (t2 - t1) * 1000


variants = {
    "full_ref": dict(method="ref"),                                       # pixel limbus fit + data-driven lid model + glint 0.5
    "ref_headterm": dict(method="ref", head_term=True),                   # + personal target map (head-pose term)
    "full_mix": dict(method="mix"),
    "full_mp": dict(method="mp"),
    "ref_scalar_lids": dict(method="ref", use_lid_model=False),           # mathematician's b_u=1.0 upper-lid-only model
    "ref_nolids": dict(method="ref", lids=False),
    "ref_lidgain1.5": dict(method="ref", lid_gain=1.5),
    "ref_glint1.0": dict(method="ref", glint=1.0),
    "ref_nofill": dict(method="ref", fill=False),
    "ref_heldout_calib": dict(method="ref", segs=("camera",)),          # target from the FIRST camera segment only
}
before = dict(j1=float(np.median([np.linalg.norm(g1[i] - c1) for i in pick])), j2=float(np.median([np.linalg.norm(g2[i] - c2) for i in pick])))
print("before", before, flush=True)
summary = {"before": before, "lp_reference": dict(after_j1=2.7, after_j2=2.8, note="LP solved against judge1")}
per = {}; outs_keep = {}
for name, v in variants.items():
    u = make_user(v["method"], v.get("b_u", 1.0), v.get("b_l", 0.0), v.get("segs", ("camera", "camera2", "camera3")),
                  **{k: v[k] for k in ("use_lid_model", "lid_gain", "head_term") if k in v})
    rows = []; tm = []
    for i in pick:
        st = []
        out, obs, tg, ta, tb = run_frame(img(i), P[i], u, v.get("lids", True), v.get("fill", True), st, v.get("glint"), T["head"][i])
        a1, a2 = judge1(out), judge2(out); tm.append((ta, tb))
        rows.append(dict(frame=int(T["frame"][i]), dot=int(T["dot"][i]), after_j1=float(np.linalg.norm(a1 - c1)), after_j2=float(np.linalg.norm(a2 - c2)),
                         before_j1=float(np.linalg.norm(g1[i] - c1)), before_j2=float(np.linalg.norm(g2[i] - c2)),
                         out_j1=a1.round(2).tolist(), out_j2=a2.round(2).tolist(),
                         shift_px=[[round(s["dx"], 2), round(-s["dy"], 2)] for s in st], invalid_px=[s["invalid_px"] for s in st]))
        if name == "full_ref": outs_keep[i] = out
    m = lambda k: round(float(np.median([r[k] for r in rows])), 2)
    mean = lambda k: round(float(np.mean([r[k] for r in rows])), 2)
    summary[name] = dict(after_j1=m("after_j1"), after_j2=m("after_j2"), mean_j1=mean("after_j1"), mean_j2=mean("after_j2"),
                         ms_observe=round(float(np.median([t[0] for t in tm])), 2), ms_warp=round(float(np.median([t[1] for t in tm])), 2),
                         median_shift_px=float(np.median([np.linalg.norm(s) for r in rows for s in r["shift_px"]])).__round__(2))
    per[name] = rows
    print(name, summary[name], flush=True)

# grid: reading | GeoWarp | nearest real camera frame (same window as lp_truth.py), plus a 3x eye zoom grid
sh = lambda im: cv2.resize(im[110:330, 70:442], (372, 220)); zm = lambda im: cv2.resize(im[180:250, 150:370], (660, 210), interpolation=cv2.INTER_CUBIC)
G, Z = [], []
for i in pick:
    near = min(cam, key=lambda c: abs(int(T["frame"][c]) - int(T["frame"][i])))
    G.append(np.hstack([sh(img(i)), sh(outs_keep[i]), sh(img(near))])); Z.append(np.hstack([zm(img(i)), zm(outs_keep[i]), zm(img(near))]))
cv2.imwrite(f"{OUT}/grid.jpg", cv2.cvtColor(np.vstack(G), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite(f"{OUT}/grid_eyes_a.jpg", cv2.cvtColor(np.vstack(Z[:6]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
cv2.imwrite(f"{OUT}/grid_eyes_b.jpg", cv2.cvtColor(np.vstack(Z[6:]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
json.dump(dict(summary=summary, frames=per), open(f"{OUT}/step2_frames.json", "w"), indent=1)

# ---------------- (b) 60-frame clip: flicker ----------------
V = np.load(f"{R}/logs/lp_truth/video.npz", allow_pickle=True)
dec = lambda b, flag=1: cv2.imdecode(np.frombuffer(b, np.uint8), flag)
u = make_user("ref"); clip = {}
for mode in ["filtered", "raw"]:
    flt = [OneEuro(fmin=1.0, beta=0.08) for _ in range(2)]; prev = [None, None]
    ins, outs, g_in, g_out, eye_in, eye_out, j1o, tms, tgs = [], [], [], [], [], [], [], [], []
    for n in range(len(V["frame"])):
        raw = dec(V["raw"][n]); crop = cv2.cvtColor(dec(V["crop"][n]), cv2.COLOR_BGR2RGB); Wm = V["W"][n]
        t0 = time.perf_counter(); p = landmarks(crop); t1 = time.perf_counter()
        obs = observe(crop, p, u["rho"], "ref"); tg = []
        for e, ob in enumerate(obs):
            dl = (np.asarray(u["c_local"][e]) - ob.to_local(ob.c)) * ob.s              # requested shift in eye-local px
            if mode == "filtered":
                if prev[e] is not None and np.linalg.norm(dl - prev[e]) > 2.0: flt[e].x = None   # saccade bypass
                prev[e] = dl; dl = flt[e](dl)
            tg.append(ob.c + dl[0] * ob.ex + dl[1] * ob.ey)
        pst = apply(crop, obs, tg, u); t2 = time.perf_counter(); tms.append(((t1 - t0) * 1000, (t2 - t1) * 1000))
        Hh, Ww = raw.shape[:2]; Wi = np.linalg.inv(Wm)
        diff = (np.abs(pst.astype(np.float32) - crop.astype(np.float32)).max(2) > 0).astype(np.float32)
        mm = cv2.GaussianBlur(cv2.dilate(diff, np.ones((5, 5))), (0, 0), 2)[..., None]
        back = cv2.warpPerspective(cv2.cvtColor(pst, cv2.COLOR_RGB2BGR), Wi, (Ww, Hh)); mb = cv2.warpPerspective(mm[..., 0], Wi, (Ww, Hh))[..., None]
        out = (mb * back + (1 - mb) * raw).astype(np.uint8)
        ins.append(raw); outs.append(out); g_in.append(judge2(crop)); g_out.append(judge2(pst)); j1o.append(judge1(pst))
        eye_in.append(crop[150:300, 100:412].astype(np.float32)); eye_out.append(pst[150:300, 100:412].astype(np.float32))
    dif = lambda L: float(np.mean([np.abs(L[i] - L[i - 1]).mean() for i in range(1, len(L))]))
    jit = lambda G: float(np.median([np.linalg.norm(G[i] - G[i - 1]) for i in range(1, len(G))]))
    err = lambda G, c: float(np.median([np.linalg.norm(g - c) for g in G]))
    clip[mode] = dict(eye_change_per_frame_in=round(dif(eye_in), 2), eye_change_per_frame_out=round(dif(eye_out), 2),
                      judge2_jitter_in_deg=round(jit(g_in), 2), judge2_jitter_out_deg=round(jit(g_out), 2),
                      judge2_err_vs_camera_in=round(err(g_in, c2), 1), judge2_err_vs_camera_out=round(err(g_out, c2), 1),
                      judge1_err_vs_camera_out=round(err(j1o, c1), 1), judge1_jitter_out_deg=round(jit(j1o), 2),
                      ms_landmarks=round(float(np.median([t[0] for t in tms])), 2), ms_geowarp=round(float(np.median([t[1] for t in tms])), 2))
    print("clip", mode, clip[mode], flush=True)
    if mode == "filtered":
        ys, xs = [], []
        for n in range(len(outs)):
            c = np.linalg.inv(V["W"][n]) @ np.array([256, 230, 1.]); ys.append(c[1] / c[2]); xs.append(c[0] / c[2])
        cy, cx = int(np.median(ys)), int(np.median(xs)); s = 170
        vw = cv2.VideoWriter(f"{OUT}/video_side.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (4 * s, 2 * s))
        cut = lambda im: cv2.resize(im[max(cy - s, 0):cy + s, max(cx - s, 0):cx + s], (2 * s, 2 * s))
        for a, b in zip(ins, outs): vw.write(np.hstack([cut(a), cut(b)]))
        vw.release()
        # eye-zoom video (crop space) for flicker inspection
        vz = cv2.VideoWriter(f"{OUT}/video_eyes_zoom.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (660, 420))
        for a, b in zip(eye_in, eye_out):
            za = cv2.resize(a[30:100, 50:270].astype(np.uint8), (660, 210), interpolation=cv2.INTER_CUBIC)
            zb = cv2.resize(b[30:100, 50:270].astype(np.uint8), (660, 210), interpolation=cv2.INTER_CUBIC)
            vz.write(cv2.cvtColor(np.vstack([za, zb]), cv2.COLOR_RGB2BGR))
        vz.release()
        cv2.imwrite(f"{OUT}/video_strip.jpg", np.vstack([np.hstack([cv2.resize(ins[n][cy - 60:cy + 40, cx - 150:cx + 150], (450, 150)),
                                                                   cv2.resize(outs[n][cy - 60:cy + 40, cx - 150:cx + 150], (450, 150))]) for n in range(0, len(outs), 6)]))
summary["clip"] = clip; summary["lp_clip_reference"] = json.load(open(f"{R}/logs/lp_truth/video.json"))
json.dump(summary, open(f"{OUT}/step2_summary.json", "w"), indent=1)
print("SUMMARY", json.dumps(summary))

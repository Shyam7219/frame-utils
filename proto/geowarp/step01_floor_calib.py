# Step 0: judge floor on the REAL camera-look crops. Step 1: per-user eyeball calibration + landmark jitter.
# usage: .venv/bin/python proto/geowarp/step01_floor_calib.py
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

T, img = load_truth(); N = len(T["frame"]); seg = T["seg"]
cam = [i for i in range(N) if seg[i].startswith("camera")]
# ---------------- Step 0 ----------------
g1 = np.array([judge1(img(i)) for i in range(N)]); g2 = np.array([judge2(img(i)) for i in range(N)])
c1, c2 = np.median(g1[cam], 0), np.median(g2[cam], 0)
d1, d2 = np.linalg.norm(g1[cam] - c1, axis=1), np.linalg.norm(g2[cam] - c2, axis=1)
# leave-one-out: each camera frame vs the median of the other camera frames (= what a perfect copy would score)
loo1 = np.median([np.linalg.norm(g1[i] - np.median(g1[[j for j in cam if j != i]], 0)) for i in cam])
loo2 = np.median([np.linalg.norm(g2[i] - np.median(g2[[j for j in cam if j != i]], 0)) for i in cam])
per_seg = {s: dict(j1=np.median(g1[[i for i in cam if seg[i] == s]], 0).round(2).tolist(),
                   j2=np.median(g2[[i for i in cam if seg[i] == s]], 0).round(2).tolist()) for s in ["camera", "camera2", "camera3"]}
dots = [i for i in range(N) if seg[i].startswith("dots")]
floor = dict(n_camera=len(cam), j1_median=c1.round(2).tolist(), j2_median=c2.round(2).tolist(),
             j1_bias_vs_00=round(float(np.linalg.norm(c1)), 2), j2_bias_vs_00=round(float(np.linalg.norm(c2)), 2),
             j1_spread_median=round(float(np.median(d1)), 2), j2_spread_median=round(float(np.median(d2)), 2),
             j1_spread_mean=round(float(d1.mean()), 2), j2_spread_mean=round(float(d2.mean()), 2),
             j1_loo=round(float(loo1), 2), j2_loo=round(float(loo2), 2), per_segment=per_seg,
             judge_corr_on_dots=dict(pitch=round(float(np.corrcoef(g1[dots, 0], g2[dots, 0])[0, 1]), 2),
                                     yaw=round(float(np.corrcoef(g1[dots, 1], g2[dots, 1])[0, 1]), 2)),
             dots_err_j1=round(float(np.median(np.linalg.norm(g1[dots] - c1, axis=1))), 2),
             dots_err_j2=round(float(np.median(np.linalg.norm(g2[dots] - c2, axis=1))), 2))
print("STEP0", json.dumps(floor), flush=True)

# ---------------- observations on all 148 crops ----------------
P = [landmarks(img(i)) for i in range(N)]
assert all(p is not None for p in P)
obs0 = [observe(img(i), P[i]) for i in range(N)]                          # free-radius pass
rho = [float(np.median([obs0[i][e].r for i in cam if obs0[i][e].n >= 12])) for e in range(2)]
rho_mp = [float(np.median([obs0[i][e].r_mp for i in cam])) for e in range(2)]
obs = [observe(img(i), P[i], rho) for i in range(N)]                       # fixed-radius pass (2-DoF)
loc = np.array([[o.to_local(o.c) for o in ob] for ob in obs])            # (N, 2 eyes, 2) eye-local
loc_mp = np.array([[o.to_local(o.iris_mp) for o in ob] for ob in obs])
loc_ref = np.array([[o.to_local(o.c_ref) for o in ob] for ob in obs])
S = np.array([[o.s for o in ob] for ob in obs])
nedge = np.array([[o.n for o in ob] for ob in obs]); rms = np.array([[o.rms for o in ob] for ob in obs])

# target: eye-local camera-look iris centre (mean over camera frames, all 3 segments) + held-out variant (segment 'camera' only)
cs_all = np.median(loc[cam], 0); cs_first = np.median(loc[[i for i in cam if seg[i] == "camera"]], 0)
cs_all_mp = np.median(loc_mp[cam], 0)
# head-pose dependence of the target (Personal Target Map check)
H = T["head"]
hp = dict(head_pitch_range=np.degrees(np.ptp(H[cam, 0])).round(2).tolist(), head_yaw_range=np.degrees(np.ptp(H[cam, 1])).round(2).tolist())
# jitter: within-segment std of eye-local position (px at crop scale), refined vs MediaPipe
def segstd(L):
    v = []
    for s in ["camera", "camera2", "camera3"]:
        ii = [i for i in cam if seg[i] == s]; v.append((L[ii] * S[ii][..., None]).std(0))
    return np.mean(v, 0)
jit = dict(used_px=segstd(loc).round(3).tolist(), refined_px=segstd(loc_ref).round(3).tolist(), mediapipe_px=segstd(loc_mp).round(3).tolist(),
           canthus_width_px=S[cam].mean(0).round(1).tolist())
# frame-to-frame (3-frame spacing) differences
def f2f(L):
    v = []
    for s in ["camera", "camera2", "camera3"]:
        ii = [i for i in cam if seg[i] == s]; Lp = L[ii] * S[ii][..., None]; v.append(np.linalg.norm(np.diff(Lp, axis=0), axis=-1))
    return np.median(np.concatenate(v), 0)
jit["f2f_used_px"] = f2f(loc).round(3).tolist(); jit["f2f_refined_px"] = f2f(loc_ref).round(3).tolist(); jit["f2f_mediapipe_px"] = f2f(loc_mp).round(3).tolist()
jit["method"] = METHOD

# rho_rot (q) and lid coupling from dots2 (held out from the dots1 test frames) + camera frames
# geometry: dot screen px -> gaze change. Use both judges' average as the angle reference AND the screen geometry.
fit_idx = [i for i in range(N) if seg[i] == "dots2"] + cam
gj = (g1 + g2 - (c1 + c2)) / 2                                              # judge-mean gaze relative to camera look (deg)
q_j = []
for e in range(2):
    X = np.c_[gj[fit_idx], np.ones(len(fit_idx))]
    Ypx = (loc[fit_idx, e] - cs_all[e]) * S[fit_idx, e][:, None]
    A = np.linalg.lstsq(X, Ypx, rcond=None)[0]
    q_j.append(dict(dx_per_deg_yaw=round(float(A[1, 0]), 3), dy_per_deg_pitch=round(float(A[0, 1]), 3)))
# screen-geometry route: dots x -> iris x (px per screen px), pixel pitch 0.15 mm (assumed 13" 1920 wide), distance from raw iris size
pos = np.array(json.load(open(f"{R}/logs/reading_dots/segments.json"))["pos"])
d2i = [i for i in range(N) if seg[i] == "dots2"]
sx = pos[T["dot"][d2i], 0]; sy = pos[T["dot"][d2i], 1]
slope = [np.polyfit(sx, (loc[d2i, e, 0] - cs_all[e, 0]) * S[d2i, e], 1)[0] for e in range(2)]
slope_y = [np.polyfit(sy, (loc[d2i, e, 1] - cs_all[e, 1]) * S[d2i, e], 1)[0] for e in range(2)]
# distance from the raw video: iris radius in the raw frame
cap = cv2.VideoCapture(f"{R}/logs/reading_dots/raw.mp4"); rr = []
for fi in range(0, 873, 40):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
    if not ok: continue
    p = landmarks(fr[:, :, ::-1].copy())
    if p is None: continue
    rr.append(np.mean([np.linalg.norm(p[468 + 1:468 + 5] - p[468], axis=1).mean(), np.linalg.norm(p[474:478] - p[473], axis=1).mean()]))
f_raw = 640 / math.tan(math.radians(40)); r_raw = float(np.median(rr))
Z = f_raw * 5.9 / r_raw * (rho_mp[0] + rho_mp[1]) / (rho[0] + rho[1])   # MP ring overestimates radius vs limbus fit: correct by ratio
mm_per_px_screen = 0.15
deg_per_screen_px = math.degrees(mm_per_px_screen / Z)
q_geo = [float(slope[e] / deg_per_screen_px) for e in range(2)]          # iris px per degree (crop scale)
rho_rot_geo = [abs(q) / math.radians(1) for q in q_geo]
# lid coupling: upper-lid apex (159/386) and lower-lid apex (145/374) local y vs iris local y, over dots2+camera
ap_u = np.array([[ob[e].to_local(P[i][[159, 386][e]])[1] for e in range(2)] for i, ob in enumerate(obs)])
ap_l = np.array([[ob[e].to_local(P[i][[145, 374][e]])[1] for e in range(2)] for i, ob in enumerate(obs)])
b_u = [float(np.polyfit(loc[fit_idx, e, 1], ap_u[fit_idx, e], 1)[0]) for e in range(2)]
b_l = [float(np.polyfit(loc[fit_idx, e, 1], ap_l[fit_idx, e], 1)[0]) for e in range(2)]
# rho_rot: anatomical prior 1.76*rho, compared with the two measured routes
rho_rot = [1.76 * r for r in rho]
user = dict(rho=rho, rho_mp=rho_mp, rho_rot=rho_rot, kappa_px=[[0, 0], [0, 0]], c_local=cs_all.tolist(), c_local_first_seg=cs_first.tolist(),
            c_local_mediapipe=cs_all_mp.tolist(), b_u=float(np.clip(np.mean(b_u), 0.6, 1.2)), b_l=float(np.clip(np.mean(b_l), 0.0, 0.5)),
            b_u_measured=b_u, b_l_measured=b_l, c1=c1.tolist(), c2=c2.tolist())
calib = dict(rho_limbus_px=np.round(rho, 2).tolist(), rho_mediapipe_px=np.round(rho_mp, 2).tolist(), rho_rot_prior_px=np.round(rho_rot, 2).tolist(),
             rho_rot_from_screen_geometry_px=np.round(rho_rot_geo, 2).tolist(), iris_px_per_screen_px=np.round(slope, 4).tolist(),
             iris_px_per_screen_px_y=np.round(slope_y, 4).tolist(),
             distance_mm=round(Z, 1), raw_iris_r_px=round(r_raw, 2), judge_regression=q_j, b_u_measured=np.round(b_u, 3).tolist(),
             b_l_measured=np.round(b_l, 3).tolist(), target_local=cs_all.round(4).tolist(), target_local_first_seg=cs_first.round(4).tolist(),
             target_shift_first_vs_all_px=(np.linalg.norm((cs_first - cs_all), axis=1) * S[cam].mean(0)).round(3).tolist(),
             target_refined_vs_mediapipe_px=(np.linalg.norm((cs_all - cs_all_mp), axis=1) * S[cam].mean(0)).round(3).tolist(),
             edges_median=np.median(nedge, 0).tolist(), fit_rms_median=np.median(rms, 0).round(3).tolist(), head=hp, jitter=jit)
print("STEP1", json.dumps(calib), flush=True)
json.dump(dict(floor=floor, calib=calib), open(f"{OUT}/step01.json", "w"), indent=1)
json.dump(user, open(f"{OUT}/user.json", "w"), indent=1)
np.savez(f"{OUT}/obs_cache.npz", P=np.array(P), g1=g1, g2=g2, loc=loc, loc_mp=loc_mp, S=S)
# visual check of the limbus fits on 6 frames
tiles = []
for i in [cam[0], cam[30], cam[60], dots[5], dots[25], dots[60]]:
    v = cv2.cvtColor(img(i), cv2.COLOR_RGB2BGR)
    for o in obs[i]:
        cv2.circle(v, (int(round(o.c_ref[0] * 8)), int(round(o.c_ref[1] * 8))), int(round(o.r * 8)), (0, 255, 0), 1, cv2.LINE_AA, 3)
        cv2.circle(v, (int(round(o.iris_mp[0] * 8)), int(round(o.iris_mp[1] * 8))), int(round(o.r_mp * 8)), (0, 0, 255), 1, cv2.LINE_AA, 3)
        ct = o.to_img(user["c_local"][obs[i].index(o)])
        cv2.drawMarker(v, (int(ct[0]), int(ct[1])), (255, 255, 0), cv2.MARKER_CROSS, 6, 1)
    tiles.append(cv2.resize(v[180:250, 150:370], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
cv2.imwrite(f"{OUT}/limbus_check.jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("saved", OUT)

"""EOTT (Brown WebGazer ETRA 2018: 51 people, laptop/desktop webcams + Tobii Pro X3-120) -> FAZE two-eye patches + gaze labels.

Labels come from the Tobii (3D eye origin + 3D gaze point, mm, tracker coordinates). Webcam frame time = 'recording start' epoch of
its page (json log) + frame position in the webm. Nothing is trusted blindly:
  * only fixations (gaze steady +-60 ms) with both eyes valid are kept;
  * the tracker->camera axis signs are NOT assumed: every variant is written and check_eott.py picks one with the estimator;
  * a time-offset sweep (check_eott.py) confirms the webcam/Tobii clocks line up.

  .venv/bin/python train/build_eott.py P_01 [P_02 ...] [--all-pages]   -> data_raw/eott/raw_<pid>.npz
"""
import os, sys, re, json, glob, math, numpy as np, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
import eyelock_ours as O, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
SRC = f"{R}/data_raw/eott_src/WebGazerETRA2018Dataset_Release20180420"; OUT = f"{R}/data_raw/eott"; os.makedirs(OUT, exist_ok=True)
STEP = int(os.environ.get("STEP", "3"))   # every 3rd webcam frame
OFFS = [round(x, 2) for x in np.arange(-0.2, 1.21, 0.1)]   # webcam frame clock vs Tobii clock sweep


def tobii(pid):
    T, G, S = [], [], []
    for line in open(f"{SRC}/{pid}/{pid}.txt"):
        try: d = json.loads(line)
        except Exception: continue
        if not (d.get("left_gaze_point_validity") and d.get("right_gaze_point_validity") and d.get("left_gaze_origin_validity") and d.get("right_gaze_origin_validity")): continue
        o = (np.array(d["left_gaze_origin_in_user_coordinate_system"]) + np.array(d["right_gaze_origin_in_user_coordinate_system"])) / 2
        p = (np.array(d["left_gaze_point_in_user_coordinate_system"]) + np.array(d["right_gaze_point_in_user_coordinate_system"])) / 2
        g = p - o; T.append(d["true_time"]); G.append(g / np.linalg.norm(g))
        S.append((np.array(d["left_gaze_point_on_display_area"]) + np.array(d["right_gaze_point_on_display_area"])) / 2)   # 0..1 of the screen, (0,0) = top-left
    T, G, S = np.array(T), np.array(G), np.array(S); i = np.argsort(T); return T[i], G[i], S[i]


def screen(pid):
    import csv
    r = next(x for x in csv.DictReader(open(f"{SRC}/participant_characteristics.csv")) if x["Participant ID"] == pid)
    return float(r["Screen Width (cm)"]) * 10, float(r["Screen Height (cm)"]) * 10, r["Setting"], float(r["Distance From Screen (cm)"]) * 10


def main():
    pids = [a for a in sys.argv[1:] if a.startswith("P_")]; all_pages = "--all-pages" in sys.argv
    lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))
    for pid in pids:
        js = glob.glob(f"{SRC}/{pid}/*.json")[0]; ev = json.load(open(js))
        start = {e["sessionId"]: e["epoch"] / 1000 for e in ev if e.get("type") == "recording start"}
        Tt, Tg, Ts = tobii(pid); SW, SH, setting, DIST = screen(pid); print(pid, setting, f"screen {SW:.0f}x{SH:.0f} mm", "tobii valid samples", len(Tt), flush=True)
        ABOVE = 10.0 if setting == "Laptop" else 25.0   # webcam centre above the top edge of the picture (lid bezel / monitor-top webcam)
        X, Y, H, TS, PG, EO = [], [], [], [], [], []
        vids = sorted(glob.glob(f"{SRC}/{pid}/*.webm"))
        if not all_pages: vids = [v for v in vids if "dot_test" in v and "instructions" not in v]
        for v in vids:
            sid = os.path.basename(v)[:-5].replace("-", "/")   # 1491423217564_3_-study-dot_test -> 1491423217564_3_/study/dot_test
            if sid not in start: print("  no start time for", sid); continue
            c = cv2.VideoCapture(v); n = 0
            while True:
                ok, im = c.read()
                if not ok: break
                n += 1
                if n % STEP: continue
                t = start[sid] + c.get(cv2.CAP_PROP_POS_MSEC) / 1000
                Hh, W = im.shape[:2]
                r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im[:, :, ::-1])))
                if not r.face_landmarks: continue
                p = np.array([[q.x * W, q.y * Hh] for q in r.face_landmarks[0]], np.float32); p68 = p[O.MP68]
                f = 0.85 * W; K = np.array([[f, 0, W / 2], [0, f, Hh / 2], [0, 0, 1.]])   # laptop webcam ~ 60-65 deg wide (no calibration given)
                ok2, rvec, tvec = cv2.solvePnP(O.ANCHORS, p68[O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
                if not ok2: continue
                Rh, _ = cv2.Rodrigues(rvec); lm = (Rh @ O.ANCHORS.T).T + tvec.T; g_o = lm[10:12].mean(0); d = np.linalg.norm(g_o)
                fwd = g_o / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
                Rn = np.stack([right, down, fwd]); Wn = np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1.]]) @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(K)
                patch = cv2.warpPerspective(np.ascontiguousarray(im[:, :, ::-1]), Wn, (256, 64)); hm = Rn @ Rh
                X.append(patch); H.append([math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])]); TS.append(t); PG.append(Rn); EO.append(g_o)
        X, PG, TS, EO = np.stack(X), np.stack(PG), np.array(TS), np.stack(EO)
        # webcam focal length is unknown per laptop: PnP distance scales with it, so scale eye positions to the measured viewing distance
        k = DIST / np.median(np.linalg.norm(EO, axis=1)); EO = EO * k; print(f"  distance scale {k:.2f} (PnP median {DIST / k:.0f} mm, measured {DIST:.0f} mm)", flush=True)
        # gaze per frame for a range of clock offsets (sync check) and axis-sign variants
        out = dict(X=X, head=np.array(H, np.float32), t=TS, eye_mm=EO.astype(np.float32))
        for off in OFFS:
            i = np.clip(np.searchsorted(Tt, TS + off), 1, len(Tt) - 1); j = np.where(np.abs(Tt[i - 1] - TS - off) < np.abs(Tt[i] - TS - off), i - 1, i)
            gap = np.abs(Tt[j] - TS - off)
            jm, jp = np.clip(np.searchsorted(Tt, TS + off - 0.06), 0, len(Tt) - 1), np.clip(np.searchsorted(Tt, TS + off + 0.06), 0, len(Tt) - 1)
            steady = np.degrees(np.arccos(np.clip((Tg[jm] * Tg[jp]).sum(1), -1, 1))) < 1.5   # fixation, not a saccade
            on = (Ts[j] > -0.02).all(1) & (Ts[j] < 1.02).all(1)   # looking at the screen
            ok = (gap < 0.02) & steady & on
            # MPII-style label: gaze = (screen point in camera coordinates) - (eye centre from our own head pose); tracker axes not used.
            # Camera at the top centre of the screen, screen in the camera plane; image x points to the user's left, y down.
            for sx in (-1, 1):
                tgt = np.stack([sx * (Ts[j][:, 0] - 0.5) * SW, Ts[j][:, 1] * SH + ABOVE, np.zeros(len(j))], 1)
                g = tgt - EO; g /= np.linalg.norm(g, axis=1, keepdims=True); gn = -np.einsum("nij,nj->ni", PG, g)
                lab = np.stack([np.arcsin(np.clip(gn[:, 1], -1, 1)), np.arctan2(gn[:, 0], gn[:, 2])], 1).astype(np.float32)
                out[f"y{sx:+d}_off{off:+.2f}"] = lab
            out[f"ok_off{off:+.2f}"] = ok
        np.savez_compressed(f"{OUT}/raw_{pid}.npz", **out); print(pid, "patches", len(X), "usable at offset 0:", int(max(out[k].sum() for k in out if k.startswith("ok_"))), flush=True)


if __name__ == "__main__":
    main()

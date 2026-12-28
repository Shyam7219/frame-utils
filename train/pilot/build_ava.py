"""AVA-256 (Meta Codec Avatars, CC BY-NC 4.0) -> pilot sample. Kaggle CPU kernel body.

Each capture has GAZ_g001..g009 segments: the subject holds gaze on one target camera per segment (target ids, e.g. 400349, are NOT
among the 80 released calibrated cameras -> no geometric label). g010 = head circles (moving head) -> skipped. Expression
words in the segment name (squint/blink/wink) -> eye-openness filter (EAR) drops closed / squinted frames.
So labels here are our estimator's (pseudo, LOOKS-type). The pilot checks what the data can still give: (1) same person, same head
pose, ~9 held gaze directions per camera = near-pairs; (2) estimator consistency inside a segment (subject holds gaze) vs spread
between segments. Gate: median within-segment std <= 3 deg, between-target spread >= 5 deg, face rate >= 0.9.
Only small range reads (remotezip) - one probe frame per camera to pick the 2 most frontal cameras, then GAZ frames only.
"""
subprocess.run("pip -q install remotezip pillow-avif-plugin", shell=True)
from remotezip import RemoteZip
from PIL import Image
try: import pillow_avif  # noqa: F401  (registers AVIF in PIL)
except ImportError: pass
B = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256/4TB/"
CAPS = os.environ.get("AVA_CAPS", "20230405--1635--AAN112,20230831--0814--ADL311").split(","); NCAM = int(os.environ.get("AVA_NCAM", "2")); EAR_MIN = float(os.environ.get("AVA_EAR", "0.18"))
rep = dict(dataset="AVA-256", captures=[c.split("--")[-1] for c in CAPS], licence="CC BY-NC 4.0", label="pseudo (our estimator) - no geometric gaze targets")
t0 = time.time(); rows = []; tried = 0
def rgb_of(data): return np.ascontiguousarray(np.array(Image.open(io.BytesIO(data)).convert("RGB")))
def K_of(cal, w, h):   # calibration is for the full-res sensor; the 4TB tier is downscaled (4096 -> w)
    Kf = np.array(cal["K"]).T; s = max(w, h) / 4096.; K = Kf.copy(); K[:2] *= s; K[2] = [0, 0, 1]; return K
for cap in CAPS:
    base = B + cap + "/decoder/"
    try:
        cal = {k["cameraId"]: k for k in requests.get(base + "camera_calibration.json", timeout=60).json()["KRT"]}
        fl = [l.split(",") for l in requests.get(base + "frame_list.csv", timeout=60).text.splitlines()[1:] if l]
    except Exception as e: rep.setdefault("errors", []).append(f"{cap}: {e}"); continue
    gaz = [(s, f) for s, f in fl if s.startswith("GAZ_") and "head_circles" not in s]
    probe = gaz[len(gaz) // 2][1]; score = {}
    for cid in sorted(cal):   # one frame per camera: keep frontal faces (small head pose) with big eyes
        try:
            with RemoteZip(base + f"image/cam{cid}.zip") as z:
                hv = set(z.namelist()); n = next((x for x in (f"cam{cid}/{int(probe):06d}.avif", f"cam{cid}/{int(probe)}.avif") if x in hv), None)
                if n is None: continue
                im = rgb_of(z.read(n))
        except Exception as e: continue
        q = normalise(im, K_of(cal[cid], im.shape[1], im.shape[0]))
        if q is not None: score[cid] = (float(np.degrees(np.hypot(*q["head"]))), q["eye_px"])
    pick = sorted(score, key=lambda c: score[c][0])[:NCAM]
    rep.setdefault("camera_pick", {})[cap.split("--")[-1]] = {c: dict(head_deg=round(score[c][0], 1), eye_px=round(score[c][1], 1)) for c in pick}
    rep.setdefault("probe_faces", {})[cap.split("--")[-1]] = f"{len(score)}/{len(cal)}"
    for cid in pick:
        with RemoteZip(base + f"image/cam{cid}.zip") as z:
            have = set(z.namelist())
            for s, f in gaz:
                n = next((x for x in (f"cam{cid}/{int(f):06d}.avif", f"cam{cid}/{int(f)}.avif") if x in have), None)
                if n is None: continue
                tried += 1; im = rgb_of(z.read(n)); q = normalise(im, K_of(cal[cid], im.shape[1], im.shape[0]))
                if q is None: continue
                rows.append(dict(pid=cap.split("--")[-1], cam=cid, seg=s[:8], **q))
        print("ava", cap, cid, len(rows), "/", tried, flush=True)
rep.update(people=len({r["pid"] for r in rows}), frames=len(rows), face_rate=round(len(rows) / max(tried, 1), 3), eye_px=stats(rows, "eye_px"))
if rows:
    keep = [r for r in rows if r["ear"] >= EAR_MIN]; rep["ear_dropped"] = len(rows) - len(keep); rep["frames_open_eyes"] = len(keep)
    E = estimate([r["patch"] for r in keep])
    within, meds = [], {}
    for key in sorted({(r["pid"], r["cam"], r["seg"]) for r in keep}):
        ii = [i for i, r in enumerate(keep) if (r["pid"], r["cam"], r["seg"]) == key]
        if len(ii) >= 3: within.append(float(np.degrees(np.hypot(*E[ii].std(0))))); meds.setdefault(key[:2], []).append(np.median(E[ii], 0))
    spread = [float(np.degrees(np.hypot(*np.std(v, 0)))) for v in meds.values() if len(v) >= 3]
    rep["within_segment_std_deg"] = dict(median=round(float(np.median(within)), 2), p90=round(float(np.percentile(within, 90)), 2)) if within else None
    rep["between_target_spread_deg"] = [round(x, 1) for x in spread]
    rep["est_range_deg"] = dict(pitch=np.degrees(np.percentile(E[:, 0], [5, 95])).round(1).tolist(), yaw=np.degrees(np.percentile(E[:, 1], [5, 95])).round(1).tolist())
    rep["near_camera_frames(est<4deg)"] = int((np.degrees(np.hypot(E[:, 0], E[:, 1])) < 4).sum())
    rep["gate_pass"] = bool(within and spread and np.median(within) <= 3 and min(spread) >= 5 and rep["face_rate"] >= 0.9)
    groups = {}
    for i, r in enumerate(keep): g = groups.setdefault("av" + r["pid"], ([], [])); g[0].append(jpg(r["patch"])); g[1].append([E[i, 0], E[i, 1], r["head"][0], r["head"][1]])
    rep["saved_frames"] = save_groups(f"{W}/ava_sample.npz", groups); montage([r["patch"] for r in keep], f"{W}/montage.jpg")
rep["runtime_s"] = round(time.time() - t0); write_report(rep)

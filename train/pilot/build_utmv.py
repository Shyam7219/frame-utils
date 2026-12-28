"""UT Multi-view Gaze (Sugano et al. CVPR'14; non-commercial scientific use, cite) -> pilot sample. Kaggle CPU kernel body.

Sample = zip 1 of 5 (s00-09, 3.8 GB) -> subjects UT_SUBJ (default s00,s01,s02) x 160 gaze targets x 8 cameras, raw images.
Fully calibrated: cparams/<cam>.txt = PMVS 3x4 P (world = camera 0), monitor.txt = monitor pose (t, R), gazedata.csv = target per
image in monitor coordinates. Label = exact geometry: target -> world -> camera, origin = our eye midpoint from PnP with the TRUE K.
Units/format of monitor.txt + gazedata.csv are parsed defensively and printed (first rows) so a unit mismatch is visible; the
estimator gate (corr >= 0.8, |bias| <= 10 deg) catches a wrong mapping.
"""
SUBJ = os.environ.get("UT_SUBJ", "s00,s01,s02").split(","); STEP = int(os.environ.get("UT_STEP", "1")); CAMS = [int(c) for c in os.environ.get("UT_CAMS", "0,1,2,3,4,5,6,7").split(",")]
ZIP = "1t2PFa_sYNJiLquNcAey3Pz5xRv6Wge2g"
rep = dict(dataset="UTMultiview", subjects=SUBJ, licence="non-commercial scientific use, cite Sugano et al. CVPR 2014")
t0 = time.time(); sz = drive(ZIP, f"{T}/ut.zip"); rep["zip_bytes"] = sz; rep["dl_s"] = round(time.time() - t0)
if not sz: rep["blocked"] = "Google Drive download failed"; write_report(rep); sys.exit(0)
zf = zipfile.ZipFile(f"{T}/ut.zip"); NL = zf.namelist(); rep["zip_entries"] = len(NL); rep["zip_head"] = NL[:12]
IDX = {}
for n in NL:   # zip root folder name is unknown -> index by the path from the subject folder on, with and without extension
    m = re.search(r"(s\d\d/.*)$", n)
    if m: IDX[m.group(1)] = n; IDX.setdefault(os.path.splitext(m.group(1))[0], n)
def find(key): return IDX.get(key)
def nums(txt): return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)]
rows, tried, fmt = [], 0, {}
for s in SUBJ:
    mon, gzd = find(f"{s}/raw/monitor.txt"), find(f"{s}/raw/gazedata.csv")
    if not mon or not gzd: rep.setdefault("missing", []).append(s); continue
    mt, gt = zf.read(mon).decode(errors="ignore"), zf.read(gzd).decode(errors="ignore")
    fmt[s] = dict(monitor_head=mt[:300], gaze_head=gt.splitlines()[:3])
    mv = nums(mt); tm, Rm = np.array(mv[:3]), np.array(mv[3:12]).reshape(3, 3)
    G = [nums(l) for l in gt.splitlines() if nums(l)]
    for i in range(0, 160, STEP):
        if i >= len(G): break
        gp = np.array((G[i] + [0, 0, 0])[:3]) if len(G[i]) <= 3 else np.array(G[i][-3:])   # x, y[, z] monitor coords (last 3 if an index column leads)
        tw = Rm @ gp + tm
        for c in CAMS:
            pf, imf = find(f"{s}/raw/img{i:03d}/cparams/{c:08d}.txt"), find(f"{s}/raw/img{i:03d}/images/{c:08d}")   # image key without extension
            if not pf or not imf: continue
            tried += 1; P = np.array(nums(zf.read(pf).decode(errors="ignore"))[-12:]).reshape(3, 4)
            K, Rc, Ch = cv2.decomposeProjectionMatrix(P)[:3]; K = K / K[2, 2]; C = (Ch[:3] / Ch[3]).ravel()
            im = cv2.imdecode(np.frombuffer(zf.read(imf), np.uint8), cv2.IMREAD_COLOR)
            if im is None: continue
            q = normalise(np.ascontiguousarray(im[:, :, ::-1]), K)
            if q is None: continue
            tc = Rc @ (tw - C)   # world -> this camera (mm)
            rows.append(dict(pid=s, img=i, cam=c, lab=label_from_target(tc, q), size=im.shape[:2], **q))
        if i % 20 == 0: print("ut", s, i, len(rows), "/", tried, flush=True)
rep["format_samples"] = fmt
rep.update(people=len({r["pid"] for r in rows}), frames=len(rows), face_rate=round(len(rows) / max(tried, 1), 3), eye_px=stats(rows, "eye_px"), image_size=list(rows[0]["size"]) if rows else None)
if rows:
    E = estimate([r["patch"] for r in rows]); lab = np.array([r["lab"] for r in rows])
    rep["label_range_deg"] = dict(pitch=np.degrees(np.percentile(lab[:, 0], [5, 95])).round(1).tolist(), yaw=np.degrees(np.percentile(lab[:, 1], [5, 95])).round(1).tolist())
    rep["agree_all"] = agreement(lab, E); rep["gate_pass"] = gate(rep["agree_all"])
    inr = np.hypot(lab[:, 0], lab[:, 1]) <= np.radians(25); rep["agree_within_25deg"] = agreement(lab[inr], E[inr])
    rep["per_camera"] = {c: agreement(lab[[r["cam"] == c for r in rows]], E[[r["cam"] == c for r in rows]]) for c in CAMS}
    rep["camera_look_frames(label<4deg)"] = int((np.degrees(np.hypot(lab[:, 0], lab[:, 1])) < 4).sum())
    groups = {}
    for i, r in enumerate(rows): g = groups.setdefault("ut" + r["pid"], ([], [])); g[0].append(jpg(r["patch"])); g[1].append([lab[i, 0], lab[i, 1], r["head"][0], r["head"][1]])
    rep["saved_frames"] = save_groups(f"{W}/utmv_sample.npz", groups); montage([r["patch"] for r in rows], f"{W}/montage.jpg")
rep["runtime_s"] = round(time.time() - t0); write_report(rep)

"""DIRL "Look at Me" (Hsu et al., TOMM 2019; non-commercial, cite) -> pilot sample. Kaggle CPU kernel body (pilot_common inlined above).

Sample = one head-pose zip (default 0 deg): 37 people x ~98 images, 1920x1080. Labels: file name <pid>_<P>P_<H>H_<V>V (degrees,
gaze relative to looking into the camera; 0H_0V = camera look). Camera intrinsics are not published -> HFOV assumed (env DIRL_HFOV).
Labels -> FAZE: (pitch, yaw) = (sv * V, sh * H) in radians, per-axis sign fitted ONCE for the whole set from the estimator
(majority over people, like SaccadeJS screen-x); gate on corr/bias AFTER the global sign, never per person.
"""
POSE = os.environ.get("DIRL_POSE", "0"); HFOV = float(os.environ.get("DIRL_HFOV", "70"))
IMG = {"-20": "1XXTM6T6koxZnsVSCrbvPjhsOqWUVz-Yx", "-10": "1i_L8KivNJszhCfXXRfO9ze8qjB_1vTgt", "0": "1lpyTfoV7Vx5QQXwhCT996ROKi6llG95r", "10": "1D3gsaxzDqABNIb5cRmnKXJpIiY60bUYb", "20": "1HHrEdQbKZVvfBAGuL3uDcOeLiOGVtg35"}
LAB = {"-20": "1Z_Rgvc5nCNb6NWGKhYCb7xYQp4JqWiPs", "-10": "1CtJSY6AXLecWnyxQoNCj6d2Ju1ESvDwX", "0": "1Ko83nazTF9aHFJPpgjX_6CIzvhu16HQv", "10": "1yow4tltpHLKVZsgJTOsPAtFnRXa-5AP5", "20": "1gBZztUMINeHNM6zayBJbHY-nZEeQfGgq"}
rep = dict(dataset="DIRL", pose=POSE, hfov_assumed=HFOV, licence="non-commercial use, cite Hsu et al. TOMM 2019")
t0 = time.time(); sz = drive(IMG[POSE], f"{T}/img.zip"); rep["zip_bytes"] = sz; rep["dl_s"] = round(time.time() - t0)
if not sz: rep["blocked"] = "Google Drive download failed"; write_report(rep); sys.exit(0)
zf = zipfile.ZipFile(f"{T}/img.zip"); names = [n for n in zf.namelist() if re.search(r"\.(jpe?g|png|bmp)$", n, re.I)]
rep["files"] = len(names); rows = []; tried = 0
for n in names:
    m = re.search(r"(\d{4})_(-?\d+)P_(-?\d+)H_(-?\d+)V", os.path.basename(n))
    if not m: continue
    tried += 1; im = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
    if im is None: continue
    rgb = np.ascontiguousarray(im[:, :, ::-1]); h, w = rgb.shape[:2]; q = normalise(rgb, K_hfov(w, h, HFOV))
    if q is None: continue
    rows.append(dict(pid=m.group(1), H=int(m.group(3)), V=int(m.group(4)), **q))
    if len(rows) % 500 == 0: print("dirl", len(rows), "/", tried, flush=True)
rep.update(people=len({r["pid"] for r in rows}), frames=len(rows), face_rate=round(len(rows) / max(tried, 1), 3), eye_px=stats(rows, "eye_px"), image_size=list(rgb.shape[:2]) if rows else None)
E = estimate([r["patch"] for r in rows]); raw = np.radians(np.array([[r["V"], r["H"]] for r in rows], float))
sg = np.sign([np.corrcoef(raw[:, k], E[:, k])[0, 1] for k in (0, 1)]); sg[sg == 0] = 1; lab = raw * sg
rep["sign_fit (pitch~V, yaw~H)"] = sg.tolist(); rep["agree_all"] = agreement(lab, E); rep["gate_pass"] = gate(rep["agree_all"])
inr = np.hypot(lab[:, 0], lab[:, 1]) <= np.radians(25); rep["agree_within_25deg"] = agreement(lab[inr], E[inr])   # our model's working range (MAXD 25)
c0 = np.array([r["H"] == 0 and r["V"] == 0 for r in rows])
rep["camera_look_frames"] = dict(n=int(c0.sum()), est_norm_deg=stats([dict(v=float(np.degrees(np.hypot(*e)))) for e in E[c0]], "v"),
                                 share_within_5deg=round(float((np.degrees(np.hypot(E[c0, 0], E[c0, 1])) < 5).mean()), 3) if c0.any() else None)
pp = {}
for i, r in enumerate(rows): pp.setdefault(r["pid"], []).append(i)
per = {pid: agreement(lab[ii], E[ii]) for pid, ii in pp.items()}
rep["per_person_gate_pass"] = sum(gate(a) for a in per.values()); rep["per_person"] = per
groups = {}
for i, r in enumerate(rows): g = groups.setdefault("dr" + r["pid"], ([], [])); g[0].append(jpg(r["patch"])); g[1].append([lab[i, 0], lab[i, 1], r["head"][0], r["head"][1]])
rep["saved_frames"] = save_groups(f"{W}/dirl_pose{POSE}.npz", groups); montage([r["patch"] for r in rows], f"{W}/montage.jpg")
rep["runtime_s"] = round(time.time() - t0); write_report(rep)

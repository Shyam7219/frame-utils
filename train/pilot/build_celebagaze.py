"""CelebAGaze (Zhang et al. GazeAnimation; CelebA-derived -> non-commercial research only) -> pilot sample. Kaggle CPU kernel body.

Input: private Kaggle dataset eyelock-celebagaze (full.tar: CelebAGaze/1 = looking at camera 22,200, /0 = away 3,563; 256x256 crops,
file names <name-slug>-<k>.jpg). UNPAIRED + binary only -> never a training pair; pilot use = real camera-look images of many
strangers for the discriminator / probe pool. Intrinsics unknown (crops) -> focal = image width (patch scale is ~invariant: d ~ f).
Checks: estimator angle separates the classes (AUC), share of class-1 within 5 deg, eye px, face rate, and how many people would
give D pairs (same person: an est<4 deg real frame + an 8-25 deg frame within D_HEAD_TOL head pose) - the trainer's cam_pairs rule.
Gate: AUC >= 0.80 and class-1 within-5-deg share >= 0.60.
"""
N1 = int(os.environ.get("CA_N1", "4000")); HTOL = float(os.environ.get("CA_HEAD_TOL", "12"))
rep = dict(dataset="CelebAGaze", licence="CelebA terms: non-commercial research only (ModelScope copy tagged Apache-2.0 by the uploader)")
t0 = time.time(); tars = glob.glob("/kaggle/input/**/full.tar", recursive=True)
if not tars: rep["blocked"] = "eyelock-celebagaze dataset not attached"; write_report(rep); sys.exit(0)
subprocess.run(f"tar -xf {tars[0]} -C {T}", shell=True, check=True)
files = {c: sorted(glob.glob(f"{T}/CelebAGaze/{c}/*.jpg")) for c in ("0", "1")}
rep["files"] = {c: len(v) for c, v in files.items()}
sel = [(f, 0) for f in files["0"]] + [(f, 1) for f in random.Random(0).sample(files["1"], min(N1, len(files["1"])))]
rows, tried = [], 0
for f, c in sel:
    im = cv2.imread(f); tried += 1
    if im is None: continue
    rgb = np.ascontiguousarray(im[:, :, ::-1]); h, w = rgb.shape[:2]; q = normalise(rgb, np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.]]))
    if q is None: continue
    rows.append(dict(pid=re.sub(r"-\d+$", "", os.path.splitext(os.path.basename(f))[0]), cls=c, **q))
    if len(rows) % 1000 == 0: print("celeba", len(rows), "/", tried, flush=True)
E = estimate([r["patch"] for r in rows]); ang = np.degrees(np.hypot(E[:, 0], E[:, 1])); cl = np.array([r["cls"] for r in rows])
def auc(pos, neg):   # P(score_pos > score_neg), score = -angle
    a = np.concatenate([pos, neg]); rk = a.argsort().argsort() + 1.; return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
rep.update(people=len({r["pid"] for r in rows}), frames=len(rows), face_rate=round(len(rows) / max(tried, 1), 3), eye_px=stats(rows, "eye_px"))
rep["class1_within_5deg"] = round(float((ang[cl == 1] < 5).mean()), 3); rep["class0_within_5deg"] = round(float((ang[cl == 0] < 5).mean()), 3)
rep["est_angle_deg"] = {"class1": stats([dict(v=x) for x in ang[cl == 1]], "v"), "class0": stats([dict(v=x) for x in ang[cl == 0]], "v")}
rep["auc_camera_vs_away"] = round(auc(-ang[cl == 1], -ang[cl == 0]), 3)
rep["gate_pass"] = bool(rep["auc_camera_vs_away"] >= 0.80 and rep["class1_within_5deg"] >= 0.60)
by = {}
for i, r in enumerate(rows): by.setdefault(r["pid"], []).append(i)
dpp = 0
for ii in by.values():
    R_ = [i for i in ii if ang[i] < 4]; O_ = [i for i in ii if 8 < ang[i] < 25]
    if any(np.degrees(np.abs(rows[r]["head"] - rows[o]["head"]).max()) < HTOL for r in R_ for o in O_): dpp += 1
rep["people_with_both_classes"] = sum(len({rows[i]["cls"] for i in ii}) == 2 for ii in by.values()); rep["d_pair_people(head_tol=%g)" % HTOL] = dpp
rep["class1_real_pool_frames(est<4deg)"] = int(((cl == 1) & (ang < 4)).sum())
groups = {}
for i, r in enumerate(rows):
    g = groups.setdefault("ca" + r["pid"], ([], [], {"cls": []})); g[0].append(jpg(r["patch"])); g[1].append([E[i, 0], E[i, 1], r["head"][0], r["head"][1]]); g[2]["cls"].append(r["cls"])
rep["saved_frames"] = save_groups(f"{W}/celebagaze_sample.npz", groups); montage([r["patch"] for r in rows if r["cls"] == 1], f"{W}/montage_cls1.jpg")
rep["runtime_s"] = round(time.time() - t0); write_report(rep)

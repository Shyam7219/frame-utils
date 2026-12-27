"""③④ Gaze redirection: Locked Gaze encoder/decoder (two-eye patch) vs public ST-ED (128x128 face), on MPIIFaceGaze.

Both models get the SAME ideal alignment (dataset head pose + camera), the SAME targets, and the SAME compositing
(eye regions pasted back into the original photo). Two judges score the result:
  J1 = ST-ED's official evaluation ResNet-50 (the paper's metric), on the re-normalised face
  J2 = independent Gaze360 estimator (yakhyo, never trained on MPIIFaceGaze), calibrated on unedited photos
"""
import sys, os, json, math, time
import numpy as np, cv2, h5py, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); BD = os.path.join(ROOT, "benchdata")
sys.path.insert(0, os.path.join(BD, "STED-gaze")); sys.path.insert(0, os.path.join(ROOT, "live"))
from core import DefaultConfig
cfg = DefaultConfig()
cfg.import_dict(dict(densenet_blocks=5, growth_rate=32, size_0d_unit=1024, num_1d_units=4, size_1d_unit=16,
                     num_2d_units=4, size_2d_unit=16), strict=False)
from models.encoder import Encoder
from models.decoder import Decoder
import torchvision, onnxruntime as ort, lpips
from skimage.metrics import structural_similarity as ssim
import eyelock as LG

DEV = torch.device("cpu")  # MPS crashes on macOS 14 with this torch
PER_SUBJECT, N_RANDOM_TARGETS = int(os.environ.get("PER_SUBJECT", 40)), 2
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- models
CONF = [(0, 1024)] + [(1, 16)] * 4 + [(2, 16)] * 4
st_enc = Encoder(sum(d for d, _ in CONF), sum((d + 1) * n for d, n in CONF), CONF)
st_dec = Decoder(sum((d + 1) * n for d, n in CONF))
ck = torch.load(os.path.join(BD, "sted_weights", "206865.pt"), map_location="cpu", weights_only=False)
st_enc.load_state_dict(ck["encoder"]); st_dec.load_state_dict(ck["decoder"])
st_enc.to(DEV).eval(); st_dec.to(DEV).eval()


class EvalNet(torch.nn.Module):  # ST-ED's evaluation ResNet-50 (gaze + head)
    def __init__(self):
        super().__init__()
        self.resnet50 = torchvision.models.resnet50(weights=None)
        self.resnet50.maxpool = torch.nn.MaxPool2d(3, 1, 1)
        self.resnet50.fc = torch.nn.Linear(2048, 4)

    def forward(self, x):
        h = self.resnet50(x); return h[:, :2], h[:, 2:]


judge1 = EvalNet(); judge1.load_state_dict(torch.load(os.path.join(BD, "sted_weights", "at_step_0140000.pth.tar"), map_location="cpu", weights_only=False))
judge1.to(DEV).eval()
judge2 = ort.InferenceSession(os.path.join(BD, "resnet18_gaze.onnx"), providers=["CPUExecutionProvider"])
lp = lpips.LPIPS(net="alex", verbose=False).to(DEV).eval()
lg_models = LG.Models()

# ---------------------------------------------------------------- geometry (faze_preprocess / ST-ED preprocessing)
FACE3D = np.load(os.path.join(BD, "sfm_face_coordinates.npy"))  # 14 pts; [9:13] eye corners, [-1] face centre


def pitchyaw_to_vec(py):
    p, y = py; return np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])


def vec_to_pitchyaw(v):
    v = v / np.linalg.norm(v); return np.array([math.asin(v[1]), math.atan2(v[0], v[2])])


def normaliser(rvec, tvec, K, origin, focal, size):
    R_head, _ = cv2.Rodrigues(rvec)
    lm = (R_head @ FACE3D.T).T + tvec.T
    g_o = lm[-1] if origin == "face" else lm[10:12].mean(0)
    dist = np.linalg.norm(g_o); S = np.diag([1, 1, 600. / dist])
    fwd = g_o / dist; down = np.cross(fwd, R_head[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    R = np.stack([right, down, fwd])
    C = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.]])
    W = C @ S @ R @ np.linalg.inv(K)
    return W, R, lm, g_o


def cam_gaze_to_norm(g_cam, R):  # faze: n_g = pitchyaw(-(R g))
    return vec_to_pitchyaw(-(R @ g_cam))


def norm_to_cam_gaze(py, R):
    return R.T @ (-pitchyaw_to_vec(py))


def sted_pre(face_rgb):
    y = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0])
    im = cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).transpose(2, 0, 1).astype(np.float32)
    return torch.from_numpy(2 * im / 255 - 1)[None].to(DEV)


def rot2d(pl, inverse=False):
    c, s = torch.cos(pl), torch.sin(pl); o, z = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0])
    m1 = torch.stack([o, z, z, z, c[:, 0], -s[:, 0], z, s[:, 0], c[:, 0]], 1).view(-1, 3, 3)
    m2 = torch.stack([c[:, 1], z, s[:, 1], z, o, z, -s[:, 1], z, c[:, 1]], 1).view(-1, 3, 3)
    m = m2 @ m1; return m.transpose(1, 2) if inverse else m


@torch.no_grad()
def sted_redirect(face_rgb, target_py):
    pls, embs = st_enc(sted_pre(face_rgb))
    t = torch.tensor([target_py], dtype=torch.float32, device=DEV)
    embs = list(embs); embs[-1] = rot2d(t) @ (rot2d(pls[-1], True) @ embs[-1])
    out = st_dec(embs)[0].clamp(-1, 1).cpu().numpy().transpose(1, 2, 0)
    return ((out + 1) * 127.5).astype(np.uint8), pls[-1][0].cpu().numpy()


def lg_redirect(eye_rgb, target_py):
    x = (eye_rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None]
    enc = lg_models.predict("encoder", {"input_image": np.ascontiguousarray(x)})
    emb, lab = enc["embeddings_flat"].reshape(1, 1344).astype(np.float32), enc["pseudo_labels_flat"].reshape(1, 12).astype(np.float32)
    dec = lg_models.predict("decoder", {"embeddings_flat": emb, "pseudo_labels_flat": lab, "gaze_por": np.array([target_py], np.float32)})
    out = np.clip(dec["gaze_redirected_image"].reshape(3, 64, 256).transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
    return out, lab[0, 10:12]


def eye_mask(W, lm, K, rvec, tvec, size):
    """Same eye-region mask for both methods: ellipses around each eye from the 3D eye corners."""
    pts = cv2.projectPoints(FACE3D[9:13], rvec, tvec, K, None)[0].reshape(-1, 2)
    m = np.zeros(size[::-1], np.float32)
    for a, b in ((0, 1), (2, 3)):
        p = cv2.perspectiveTransform(pts[[a, b]][None].astype(np.float64), W)[0]
        c = p.mean(0); w = np.linalg.norm(p[0] - p[1]); ang = math.degrees(math.atan2(*(p[1] - p[0])[::-1]))
        cv2.ellipse(m, (int(c[0]), int(c[1])), (int(w * .75), int(w * .42)), ang, 0, 360, 1., -1)
    return cv2.GaussianBlur(m, (0, 0), max(1., size[0] / 128))


def paste_back(img, patch, W, mask):
    H, Wd = img.shape[:2]; Winv = np.linalg.inv(W)
    p = cv2.warpPerspective(patch.astype(np.float32), Winv, (Wd, H), flags=cv2.INTER_LINEAR)
    a = cv2.warpPerspective(mask, Winv, (Wd, H), flags=cv2.INTER_LINEAR)[..., None]
    return (img * (1 - a) + p * a).astype(np.uint8)


@torch.no_grad()
def judge1_gaze(img_rgb, W_face):
    face = cv2.warpPerspective(img_rgb, W_face, (128, 128))
    g, _ = judge1(sted_pre(face)); return g[0].cpu().numpy()


def judge2_raw(img_rgb, rvec, tvec, K):
    pts = cv2.projectPoints(FACE3D, rvec, tvec, K, None)[0].reshape(-1, 2)
    c = pts.mean(0); s = 2.2 * np.linalg.norm(pts[9] - pts[12])
    x0, y0 = int(max(c[0] - s / 2, 0)), int(max(c[1] - s * .45, 0)); crop = img_rgb[y0:int(c[1] + s * .55), x0:int(c[0] + s / 2)]
    x = cv2.resize(crop, (448, 448)).astype(np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    yl, pl = judge2.run(None, {judge2.get_inputs()[0].name: x})
    def dec(l):
        e = np.exp(l - l.max()); p = e / e.sum(); return float((p * np.arange(90)).sum() * 4 - 180)
    return np.radians([dec(pl[0]), dec(yl[0])])  # pitch, yaw (judge's own convention)


def ang_err(a, b):  # degrees between two pitch/yaw directions
    va, vb = pitchyaw_to_vec(a), pitchyaw_to_vec(b)
    return math.degrees(math.acos(np.clip(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb), -1, 1)))


@torch.no_grad()
def lpips_ssim(a_rgb, b_rgb, W_face):
    fa, fb = cv2.warpPerspective(a_rgb, W_face, (128, 128)), cv2.warpPerspective(b_rgb, W_face, (128, 128))
    t = lambda x: torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1)[None].to(DEV)
    return float(lp(t(fa), t(fb))), float(ssim(fa, fb, channel_axis=2, data_range=255))


# ---------------------------------------------------------------- run
def main():
    sup = h5py.File(os.path.join(BD, "MPIIFaceGaze_supplementary.h5"), "r")
    rows = []; t0 = time.time()
    for pid in sorted(sup.keys()):
        g = sup[pid]; n = g["file_name"].shape[0]
        for i in np.linspace(0, n - 1, PER_SUBJECT).astype(int):
            img = cv2.imread(os.path.join(BD, "MPIIFaceGaze", g["file_name"][i].decode()))
            if img is None: continue
            fx, fy, cx, cy = g["camera_parameters"][i]; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
            img = cv2.undistort(img, K, g["distortion_parameters"][i]); rgb = img[:, :, ::-1].copy()
            rvec, tvec = g["head_pose"][i, :3].reshape(3, 1), g["head_pose"][i, 3:].reshape(3, 1)
            Wf, Rf, lm, go_f = normaliser(rvec, tvec, K, "face", 500, (128, 128))
            We, Re, _, go_e = normaliser(rvec, tvec, K, "eyes", 1300, (256, 64))
            gt_cam = g["3d_gaze_target"][i] - go_f; gt_cam /= np.linalg.norm(gt_cam)
            gt_f = cam_gaze_to_norm(gt_cam, Rf)
            face = cv2.warpPerspective(rgb, Wf, (128, 128)); eyes = cv2.warpPerspective(rgb, We, (256, 64))
            mf, me = eye_mask(Wf, lm, K, rvec, tvec, (128, 128)), eye_mask(We, lm, K, rvec, tvec, (256, 64))
            j1_orig = judge1_gaze(rgb, Wf); j2_orig = judge2_raw(rgb, rvec, tvec, K)
            targets = [np.zeros(2)] + [np.radians([rng.uniform(-20, 20), rng.uniform(-25, 25)]) for _ in range(N_RANDOM_TARGETS)]
            for k, tgt_f in enumerate(targets):  # targets defined in face-normalised space
                v = norm_to_cam_gaze(tgt_f, Rf); tgt_e = cam_gaze_to_norm(v, Re)
                s_face, s_est = sted_redirect(face, tgt_f); s_img = paste_back(rgb, s_face, Wf, mf)
                l_eyes, l_est = lg_redirect(eyes, tgt_e); l_img = paste_back(rgb, l_eyes, We, me)
                row = dict(pid=pid, i=int(i), kind="camera" if k == 0 else "random", gt=gt_f.tolist(), tgt=tgt_f.tolist(),
                           j1_orig=j1_orig.tolist(), j2_orig=j2_orig.tolist(),
                           sted_est_err=ang_err(s_est, gt_f), lg_est_err=ang_err(vec_to_pitchyaw(-(Rf @ norm_to_cam_gaze(l_est, Re))), gt_f))
                for name, out in (("sted", s_img), ("lg", l_img)):
                    row[f"{name}_j1"] = judge1_gaze(out, Wf).tolist(); row[f"{name}_j2"] = judge2_raw(out, rvec, tvec, K).tolist()
                    row[f"{name}_lpips"], row[f"{name}_ssim"] = lpips_ssim(rgb, out, Wf)
                rows.append(row)
            if len(rows) % 60 == 0:
                print(f"{len(rows)} redirections per model done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(rows, open(os.path.join(ROOT, "bench", "gaze_rows.json"), "w"))
    summarise(rows)


def summarise(rows):
    gt = np.array([r["gt"] for r in rows]); tg = np.array([r["tgt"] for r in rows])
    out = {}
    # J1 floor (judge on unedited photo vs truth)
    j1o = np.array([r["j1_orig"] for r in rows])
    out["judge1_floor_deg"] = float(np.mean([ang_err(a, b) for a, b in zip(j1o, gt)]))
    # J2 calibration: least-squares linear map judge->truth on unedited photos (removes convention differences)
    j2o = np.array([r["j2_orig"] for r in rows]); A = np.c_[j2o, np.ones(len(j2o))]; M, *_ = np.linalg.lstsq(A, gt, rcond=None)
    cal = lambda x: np.c_[np.array(x), np.ones(len(x))] @ M
    out["judge2_floor_deg"] = float(np.mean([ang_err(a, b) for a, b in zip(cal(j2o), gt)]))
    for name in ("lg", "sted"):
        j1 = np.array([r[f"{name}_j1"] for r in rows]); j2 = cal([r[f"{name}_j2"] for r in rows])
        e1 = np.array([ang_err(a, b) for a, b in zip(j1, tg)]); e2 = np.array([ang_err(a, b) for a, b in zip(j2, tg)])
        cam = np.array([r["kind"] == "camera" for r in rows])
        out[name] = dict(redirect_err_judge1=float(e1.mean()), redirect_err_judge2=float(e2.mean()),
                         eye_contact_err_judge1=float(e1[cam].mean()), eye_contact_err_judge2=float(e2[cam].mean()),
                         own_gaze_estimate_err=float(np.mean([r[f"{name}_est_err"] for r in rows])),
                         lpips=float(np.mean([r[f"{name}_lpips"] for r in rows])), ssim=float(np.mean([r[f"{name}_ssim"] for r in rows])))
    out["n_redirections_per_model"] = len(rows)
    json.dump(out, open(os.path.join(ROOT, "bench", "gaze_results.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarise(json.load(open(os.path.join(ROOT, "bench", "gaze_rows.json"))))
    else:
        main()

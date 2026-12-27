"""② Landmarks: Locked Gaze landmark model vs MediaPipe Face Landmarker, on COFW-68 (NME) + our recordings (steadiness)."""
import sys, os, json, glob, time
import numpy as np, cv2, h5py, scipy.io as sio
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, "live"))
import eyelock as E
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

BD = os.path.join(ROOT, "benchdata"); D = os.path.join(BD, "cofw68-benchmark", "COFW68_Data")
models = E.Models()
# MediaPipe 478 -> dlib-68 (common mapping; jaw/brow conventions differ slightly, eyes match well)
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
        71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
        168, 197, 5, 4, 75, 97, 2, 326, 305,
        33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
EYES = list(range(36, 48))


def lg_landmarks(img, box):
    """Locked Gaze landmarks from a face box (same crop + decoding as the app)."""
    crop = E.square(box, .2); cx, cy, cw, ch = crop; H, W = img.shape[:2]
    face = np.zeros((ch, cw, 3), np.uint8)
    rx0, ry0, rx1, ry1 = max(cx, 0), max(cy, 0), min(cx + cw, W), min(cy + ch, H)
    face[ry0 - cy:ry1 - cy, rx0 - cx:rx1 - cx] = img[ry0:ry1, rx0:rx1]
    inp, t = E.letterbox(face, 160, 160)
    k, c = models.landmarks(cv2.cvtColor(inp.astype(np.float32), cv2.COLOR_BGR2GRAY))
    return np.stack([(k[:68] - t[1]) / t[0] + cx, (k[68:] - t[3]) / t[2] + cy], 1)


lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=os.path.join(BD, "face_landmarker.task")), num_faces=1,
    min_face_detection_confidence=.2, min_face_presence_confidence=.2))


def mp_landmarks(img, box=None, scale=1.):
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else img
    r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))))
    if not r.face_landmarks: return None
    h, w = im.shape[:2]; p = r.face_landmarks[0]
    return np.array([[p[i].x * w / scale, p[i].y * h / scale] for i in MP68])


def nme(pred, gt, idx):
    io = np.linalg.norm(gt[36] - gt[45]); return float(np.linalg.norm(pred[idx] - gt[idx], axis=1).mean() / io)


def cofw():
    f = h5py.File(os.path.join(D, "COFW_test_color.mat"), "r"); boxes = sio.loadmat(os.path.join(D, "cofw68_test_bboxes.mat"))["bboxes"]
    res = {"Locked Gaze": dict(all=[], eyes=[], fail=0, ms=0.), "MediaPipe": dict(all=[], eyes=[], fail=0, ms=0.)}
    for i in range(507):
        im = np.array(f[f["IsT"][0][i]]); im = np.transpose(im, (2, 1, 0)) if im.ndim == 3 else np.stack([im.T] * 3, -1)
        img = np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        gt = sio.loadmat(os.path.join(D, "test_annotations", f"{i + 1}_points.mat"))["Points"].astype(np.float64)
        bx = boxes[i].astype(float)  # x, y, w, h
        for name, fn in (("Locked Gaze", lambda: lg_landmarks(img, tuple(bx))), ("MediaPipe", lambda: mp_landmarks(img, scale=2.))):
            c = time.perf_counter(); p = fn(); res[name]["ms"] += time.perf_counter() - c
            if p is None: res[name]["fail"] += 1; continue
            res[name]["all"].append(nme(p, gt, list(range(68)))); res[name]["eyes"].append(nme(p, gt, EYES))
    out = {}
    for n, r in res.items():
        a = np.array(r["all"]); e = np.array(r["eyes"])
        out[n] = dict(nme_all=100 * a.mean(), nme_eyes=100 * e.mean(), fail_rate_10pct=100 * float((a > .10).mean()),
                      no_face=r["fail"], ms=1000 * r["ms"] / 507)
    return out


def steadiness(rec, secs=(0, 5)):
    """Eye-corner jitter while staring still (frame-to-frame movement / inter-ocular distance, %)."""
    F = sorted(glob.glob(os.path.join(ROOT, "testset", rec, "*.jpg"))); TS = json.load(open(os.path.join(ROOT, "testset", rec, "timestamps.json")))
    det = E.Pipeline(models, 1.0, "max", False); out = {}
    for name in ("Locked Gaze", "MediaPipe"):
        prev, j = None, []
        for fp, t in zip(F, TS):
            if not (secs[0] <= t < secs[1]): continue
            img = cv2.imread(fp)
            if name == "Locked Gaze":
                b = det.detect(img); p = lg_landmarks(img, b) if b else None
            else:
                p = mp_landmarks(img)
            if p is None: prev = None; continue
            io = np.linalg.norm(p[36] - p[45])
            if prev is not None: j.append(np.linalg.norm(p[EYES] - prev[EYES], axis=1).mean() / io)
            prev = p
        out[name] = 100 * float(np.median(j)) if j else None
    return out


if __name__ == "__main__":
    R = {"COFW-68": cofw()}; print(json.dumps(R["COFW-68"], indent=1), flush=True)
    for rec in ("rec1", "rec3", "recwin"):
        R[f"steadiness_{rec}"] = steadiness(rec); print(rec, R[f"steadiness_{rec}"], flush=True)
    json.dump(R, open(os.path.join(ROOT, "bench", "landmark_results.json"), "w"), indent=1)

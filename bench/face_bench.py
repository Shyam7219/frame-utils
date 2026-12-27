"""① Face detection: Locked Gaze face model vs MediaPipe BlazeFace, on WIDER FACE (meeting-like subset) + our recordings."""
import sys, os, json, glob, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, os.path.join(ROOT, "live"))
import eyelock as E
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

BD = os.path.join(ROOT, "benchdata")
models = E.Models()


def lg_detect(img):
    """All face boxes from the Locked Gaze detector (same decoding as the app, every cluster kept)."""
    inp, t = E.letterbox(img, 368, 208)
    o = models.predict("face", {"input": (inp.astype(np.float32) / 255).transpose(2, 0, 1)[None]})
    bbox, cov = o["output_bbox"].reshape(4, 13, 23), o["output_cov/Sigmoid"].reshape(13, 23)
    rects, w = [], []
    for y, x in zip(*np.where(cov >= .1)):
        ax, ay = x * 16 + .5, y * 16 + .5
        x0, y0, x1, y1 = ax - bbox[0, y, x] * 35, ay - bbox[1, y, x] * 35, ax + bbox[2, y, x] * 35, ay + bbox[3, y, x] * 35
        if x1 > x0 and y1 > y0: rects.append([x0, y0, x1 - x0, y1 - y0]); w.append(cov[y, x])
    if not rects: return []
    rects, w = np.array(rects), np.array(w); vis = np.zeros(len(rects), bool); out = []
    for s in np.argsort(-w):
        if vis[s]: continue
        acc, tot, mx = np.zeros(4), 0., 0.
        for j in range(len(rects)):
            if vis[j]: continue
            a, b = rects[s], rects[j]
            iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
            ov = iw * ih
            if j == s or 1 - ov / max(a[2] * a[3] + b[2] * b[3] - ov, 1e-20) < .45:
                vis[j] = True; acc += b * w[j]; tot += w[j]; mx = max(mx, w[j])
        r = acc / tot
        out.append(([(r[0] - t[1]) / t[0], (r[1] - t[3]) / t[2], r[2] / t[0], r[3] / t[2]], float(mx)))
    return out


mp_det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
    base_options=mpt.BaseOptions(model_asset_path=os.path.join(BD, "blaze_face_short_range.tflite")), min_detection_confidence=.3))


def mp_detect(img):
    res = mp_det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return [([d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width, d.bounding_box.height], d.categories[0].score) for d in res.detections]


def iou(a, b):
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = iw * ih; return i / max(a[2] * a[3] + b[2] * b[3] - i, 1e-9)


def wider_subset(max_imgs=300, min_w=80, max_faces=3):
    lines = open(os.path.join(BD, "wider_face_split", "wider_face_val_bbx_gt.txt")).read().split("\n"); i = 0; out = []
    while i < len(lines) and lines[i].strip():
        name = lines[i].strip(); n = int(lines[i + 1]); boxes = []
        for k in range(max(n, 1)):
            v = list(map(int, lines[i + 2 + k].split()[:10]))
            if n and v[7] == 0 and v[2] > 0: boxes.append(v[:4])  # v[7]=invalid flag
        i += 2 + max(n, 1)
        if 1 <= len(boxes) <= max_faces and min(b[2] for b in boxes) >= min_w: out.append((name, boxes))
    rng = np.random.default_rng(0); rng.shuffle(out); return out[:max_imgs]


def eval_wider(fn, data, thr=.5):
    tp = fp = fn_ = 0; t = 0.
    for name, gts in data:
        img = cv2.imread(os.path.join(BD, "WIDER_val", "images", name))
        c = time.perf_counter(); dets = [d for d, s in fn(img) if s >= .5]; t += time.perf_counter() - c
        used = set()
        for g in gts:
            best, bj = 0, -1
            for j, d in enumerate(dets):
                if j in used: continue
                v = iou(g, d)
                if v > best: best, bj = v, j
            if best >= thr: tp += 1; used.add(bj)
            else: fn_ += 1
        fp += len(dets) - len(used)
    return dict(recall=tp / max(tp + fn_, 1), precision=tp / max(tp + fp, 1), ms=1000 * t / len(data))


def eval_recording(fn, rec, step=3):
    F = sorted(glob.glob(os.path.join(ROOT, "testset", rec, "*.jpg")))[::step]; found = 0; centres = []; t = 0.
    for fp in F:
        img = cv2.imread(fp); c = time.perf_counter(); d = [x for x, s in fn(img) if s >= .5]; t += time.perf_counter() - c
        if d:
            found += 1; b = max(d, key=lambda r: r[2] * r[3]); centres.append((b[0] + b[2] / 2, b[1] + b[3] / 2, b[2]))
    c = np.array(centres); jit = float(np.median(np.abs(np.diff(c[:, :2], axis=0)).sum(1) / c[1:, 2])) if len(c) > 2 else 0
    return dict(found=found / len(F), jitter=jit, ms=1000 * t / len(F))


if __name__ == "__main__":
    data = wider_subset(); res = {}
    print(f"WIDER FACE meeting-like subset: {len(data)} images, {sum(len(g) for _, g in data)} faces", flush=True)
    for name, fn in (("Locked Gaze face", lg_detect), ("MediaPipe BlazeFace", mp_detect)):
        r = {"wider@0.5": eval_wider(fn, data, .5), "wider@0.3": eval_wider(fn, data, .3)}
        for rec in ("rec1", "rec3", "recwin"): r[rec] = eval_recording(fn, rec)
        res[name] = r; print(name, json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(ROOT, "bench", "face_results.json"), "w"), indent=1)

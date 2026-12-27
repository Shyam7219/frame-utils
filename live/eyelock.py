#!/usr/bin/env python3
"""eyelock: real-time eye-contact correction for an Apple Silicon Mac (M1+).

Python port of the frame pipeline in Locked Gaze (MIT, github.com/albond/locked-gaze,
Native/LGFramePipeline.mm + Sources/Core/LandmarkHead.swift).

Model weights are NOT part of this project. By default they are loaded, read-only,
from a locally installed copy of the free Locked Gaze app
(/Applications/Locked Gaze.app/Contents/Resources/Models); their own terms apply.

Usage:
  python eyelock.py run [--preview] [--strength 1.0] [--camera 0]   # live -> OBS Virtual Camera
  python eyelock.py image in.jpg out.jpg                              # one still image
  python eyelock.py bench                                             # model speed check
"""
import argparse, json, math, os, sys, time
import numpy as np
import cv2

MODELS = os.environ.get("EYELOCK_MODELS", "/Applications/Locked Gaze.app/Contents/Resources/Models")

ANCHORS = np.array([
    [0.0583285689, -7.6068878174, -15.6978569031], [-0.1037741378, 8.6476440430, -22.1310577393],
    [-0.2447226197, 23.3746013641, -31.4599514008], [-0.3765539825, 35.0937423706, -36.4029617309],
    [-12.3622055054, 46.7120895386, -14.9832811356], [-7.1424574852, 49.0878067017, -18.2947559357],
    [-0.2038182765, 50.2790718079, -19.5088043213], [6.8097014427, 49.1204795837, -18.3510112762],
    [12.0658283234, 46.7335357666, -15.0244798660], [-46.2558021545, -1.6484832764, 2.8722748756],
    [-19.0150337219, 1.5302906036, -3.1016001701], [19.1684207916, 1.4967899323, -2.8367133141],
    [46.1024169922, -1.3785972595, 3.0660386086]], dtype=np.float64)
POSE_IDX = [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 42, 45]
EYE_IDX = [37, 38, 40, 41, 43, 44, 46, 47]
RIGID_IDX = list(range(0, 17)) + list(range(27, 36))  # jaw + nose: move with the head, not the eyes


class Bypass(Exception):
    pass


# Gating profiles (degrees). "safe" = Locked Gaze's original limits.
# "max" keeps correcting at larger head tilts / glances; fades start later and end later.
PROFILES = {
    "safe": dict(eye_yaw=(20, 30), eye_pitch=(20, 30), head_yaw_fade=(25, 30), head_pitch_fade=(15, 25),
                 head_pitch_max=30, head_yaw_max=35, fade_step=.1),
    "max": dict(eye_yaw=(32, 45), eye_pitch=(30, 42), head_yaw_fade=(32, 40), head_pitch_fade=(28, 38),
                head_pitch_max=40, head_yaw_max=42, fade_step=.06),
}


# ---------------------------------------------------------------- models
class Models:
    def __init__(self, directory=MODELS):
        import coremltools as ct
        if not os.path.isdir(directory):
            sys.exit(f"Models not found at {directory}. Install the free 'Locked Gaze' app from the Mac App Store.")
        self.m, self.out = {}, {}
        for key in ("face", "landmarks", "encoder", "decoder"):
            spec = json.load(open(os.path.join(directory, f"{key}.json")))
            self.out[key] = spec["outputs"]
            self.m[key] = ct.models.CompiledMLModel(os.path.join(directory, f"{key}.mlmodelc"),
                                                    compute_units=ct.ComputeUnit.ALL)
        h = json.load(open(os.path.join(directory, "landmarks.head.json")))
        self.kw = np.array(h["keypoint_weights"], np.float32); self.kb = np.array(h["keypoint_bias"], np.float32)
        self.cw = np.array(h["confidence_weights"], np.float32); self.cb = np.array(h["confidence_bias"], np.float32)
        self.ca = np.array(h["confidence_a"], np.float32); self.cbb = np.array(h["confidence_b"], np.float32)
        ys, xs = np.mgrid[0:160, 0:160]
        gx = xs.reshape(-1).astype(np.float32); gy = ys.reshape(-1).astype(np.float32)
        self.basis = np.stack([np.ones_like(gx), gx, gy, gx * gx, gy * gy], 1)

    def predict(self, key, inputs):
        r = self.m[key].predict(inputs)
        return {logical: np.asarray(r[actual]) for logical, actual in self.out[key].items()}

    def landmarks(self, gray160):
        hm = self.predict("landmarks", {"input": gray160.reshape(1, 1, 160, 160).astype(np.float32)})["heatmaps"]
        x = hm.reshape(72, -1).astype(np.float32)
        np.maximum(x, x * 0.01, out=x)  # leaky ReLU
        x -= x.max(axis=1, keepdims=True)
        np.exp(x, out=x)
        x /= x.sum(axis=1, keepdims=True)
        x[x < 1e-5] = 0
        p = x
        s, mx, my, xx, yy = (p @ self.basis).T  # one matmul: sum, E[x], E[y], E[x^2], E[y^2]
        var = np.maximum((xx - 2 * mx * mx + mx * mx * s) + (yy - 2 * my * my + my * my * s), 0)
        coords = np.concatenate([mx, my])
        scores = 1 - np.clip((0.5 * var + self.cbb) / self.ca, 0, 1)
        return self.kw @ coords + self.kb, self.cw @ scores + self.cb


# ---------------------------------------------------------------- helpers
def letterbox(img, w, h):
    ratio = min(w / img.shape[1], h / img.shape[0])
    rw = int(np.clip(int(img.shape[1] * ratio + 0.5), 1, w)); rh = int(np.clip(int(img.shape[0] * ratio + 0.5), 1, h))
    x, y = (w - rw) // 2, (h - rh) // 2
    sx, sy = rw / img.shape[1], rh / img.shape[0]
    out = np.zeros((h, w, 3), np.uint8)
    out[y:y + rh, x:x + rw] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LANCZOS4 if max(sx, sy) > 1 else cv2.INTER_AREA)
    return out, (sx, x + (sx - 1) / 2, sy, y + (sy - 1) / 2)


def square(r, expansion):
    x, y, w, h = r
    cx, cy = x + w * .5, y + h * .5
    radius = max(w * .5 * (1 + expansion), h * .5 * (1 + expansion))
    if not np.isfinite(radius) or radius < 0 or radius > 4096:
        return None
    side = int(round(radius * 2))
    return (int(round(cx - side * .5)), int(round(cy - side * .5)), side, side)


class OneEuro:
    def __init__(self):
        self.init = False

    def __call__(self, pts):
        if not self.init:
            self.prev, self.raw, self.d, self.init = pts.copy(), pts.copy(), np.zeros_like(pts), True
        rate = 30 / (2 * math.pi); da = 1 / (rate + 1)
        self.d += da * ((pts - self.raw) * 30 - self.d); self.raw = pts.copy()
        cutoff = 5 + np.abs(self.d)
        self.prev = self.prev + cutoff / (rate + cutoff) * (pts - self.prev)
        return self.prev.copy()


class Features:
    def __init__(self, prof):
        self.prof = prof
        self.mean_aspect, self.pa, self.ya, self.frames, self.blink = .3, 0., 0., 0, False

    @staticmethod
    def trans(a, s, e):
        t = np.clip((abs(a) - s * math.pi / 180) / ((e - s) * math.pi / 180), 0, 1)
        return t * t * t * (10 + t * (-15 + 6 * t))

    def adv(self, old, want):
        # smaller step = gentler hand-over between corrected and real gaze (no visible jump)
        s = self.prof["fade_step"]
        return old + np.clip(want - old, -s, s)

    def target(self, labels, p, head):
        aspect = 1e10
        for b in (36, 42):
            w = np.linalg.norm(p[b] - p[b + 3])
            if w < 1e-5:
                raise Bypass("degenerate_eyelids")
            aspect = min(aspect, (np.linalg.norm(p[b + 1] - p[b + 5]) + np.linalg.norm(p[b + 2] - p[b + 4])) / (2 * w))
        self.frames += 1; self.mean_aspect += .02 * (aspect - self.mean_aspect)
        prev = self.blink
        self.blink = self.frames > 5 and not (aspect > .65 * self.mean_aspect and aspect >= .15)
        if prev and not self.blink:
            self.frames = 0
        pitch, yaw = float(labels[10]), float(labels[11])
        P = self.prof
        self.ya = self.adv(self.ya, 1 - (1 - self.trans(yaw, *P["eye_yaw"])) * (1 - self.trans(head[1], *P["head_yaw_fade"])))
        self.pa = 1. if self.blink else self.adv(self.pa, 1 - (1 - self.trans(pitch, *P["eye_pitch"])) * (1 - self.trans(head[0], *P["head_pitch_fade"])))
        if TUNE.get("no_fade"):
            self.ya = 0.; self.pa = 1. if self.blink else 0.
        self.diag = (pitch, yaw, self.pa, self.ya)
        return np.array([self.pa * pitch, self.ya * yaw], np.float32)


def geometry(p, width, height):
    f = (width / 2.) / math.tan(40 * math.pi / 180)
    cam = np.array([[f, 0, width / 2.], [0, f, height / 2.], [0, 0, 1]], np.float64)
    img = p[POSE_IDX].astype(np.float64)
    if np.linalg.svd(img - img.mean(0), compute_uv=False)[1] < 1e-3:
        raise Bypass("degenerate_face_geometry")
    ok, rvec, tvec = cv2.solvePnP(ANCHORS, img, cam, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise Bypass("invalid_face_geometry")
    rvec, tvec = cv2.solvePnPRefineLM(ANCHORS, img, cam, None, rvec, tvec,
                                      (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-8))
    rd, _ = cv2.Rodrigues(rvec); td = tvec.reshape(3)
    if np.any((ANCHORS @ rd.T + td)[:, 2] <= 1e-5):
        raise Bypass("pose_behind_camera")
    ax = np.float32(math.atan2(-rd[1, 2], rd[2, 2])); ay = np.float32(math.asin(np.clip(rd[0, 2], -1, 1)))
    az = np.float32(math.atan2(-rd[0, 1], rd[0, 0]))
    sx, cx, sy, cy, sz, cz = map(np.float32, (math.sin(ax), math.cos(ax), math.sin(ay), math.cos(ay), math.sin(az), math.cos(az)))
    R = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
         @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32))
    t = td.astype(np.float32)
    origin = ((R @ ANCHORS[10].astype(np.float32) + t) + (R @ ANCHORS[11].astype(np.float32) + t)) * .5 + np.array([0, -.5, 0], np.float32)
    dist = float(np.linalg.norm(origin))
    if dist < 1e-5 or origin[2] <= 0:
        raise Bypass("invalid_gaze_origin")
    fwd = origin / dist
    down = np.cross(fwd, R[:, 0])
    if np.linalg.norm(down) < 1e-5:
        raise Bypass("degenerate_head_orientation")
    down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
    normal = np.stack([right, down, fwd])
    d = normal @ R[:, 2]
    H = (np.array([[1300, 0, 128], [0, 1300, 32], [0, 0, 1]], np.float64) @ np.diag([1, 1, 600 / dist])
         @ normal.astype(np.float64) @ np.linalg.inv(cam))
    head = np.array([math.asin(np.clip(d[1], -1, 1)), math.atan2(d[0], d[2])], np.float32)
    return H, head, float(t[2])


def eye_mask(pts):
    if not np.all(np.isfinite(pts)) or np.any(pts[:, 0] < 0) or np.any(pts[:, 1] < 0) or np.any(pts[:, 0] >= 256) or np.any(pts[:, 1] >= 64):
        raise Bypass("eye_contour_outside_patch")
    m = np.zeros((64, 256), np.uint8)
    polys = [np.rint(pts[i * 6:(i + 1) * 6] * 256).astype(np.int32) for i in range(2)]
    cv2.fillPoly(m, polys, 255, cv2.LINE_8, 8)
    return m


KERNEL = np.array([[0, 0, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0]], np.uint8)
SHARPEN = np.array([[0, -.3, 0], [-.3, 2.2, -.3], [0, -.3, 0]], np.float32)
EYE_SHARP, EYE_GRAIN = 0.85, 0.75  # inside-eye unsharp amount, grain vs camera
# all tunable knobs in one place (tuned by the expert chain on a fixed recording)
TUNE = dict(eye_sharp=1.8, eye_grain=0.75, grain_corr=0.85, eye_ema=0.8, skin_ema=0.45, deadzone=0.8, core_blur=1.0, follow_start=0.5, follow_span=0.6, motion_start=0.6, motion_span=1.0, l_match=1.0, inner_match=True, ema_lowfreq=False, sharp_target=1.0, hybrid=False, hyb_t0=6.0, hyb_span=10.0, hyb_dilate=2, od_pitch=1.0, od_yaw=1.0, anchor=0.0, motion_mix=1.0, fade_in_s=0.35, edge_span=8.0, soft_handover=False)
SHARPEN_SOFT = np.array([[0, -.2, 0], [-.2, 1.8, -.2], [0, -.2, 0]], np.float32)


class Polish:
    """Blend clean-up that reduces the 'pasted patch' look (off = original Locked Gaze blend)."""
    def __init__(self, on=True, ema=None, deadzone=None):
        self.on, self.prev = on, None
        self.ema = TUNE["skin_ema"] if ema is None else ema
        self.deadzone = TUNE["deadzone"] if deadzone is None else deadzone
        self.prev_eye = self.noise = self.amt = self.anchor = self.lr = None

    def reset(self):
        self.prev = self.prev_eye = self.anchor = None


def eye_aperture(pts12):
    """Mean eye-openness (height/width) of two 6-point eye contours (68-pt order 36-41, 42-47)."""
    r = []
    for b in (0, 6):
        e = pts12[b:b + 6]
        w = np.linalg.norm(e[0] - e[3])
        r.append((np.linalg.norm(e[1] - e[5]) + np.linalg.norm(e[2] - e[4])) / (2 * max(w, 1e-6)))
    return float(np.mean(r))


def lap_var(img, m):
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F)[m].var()) if m.sum() > 30 else 0.


_SH = {"s": None, "n": 0}


def natural_match(sharp, patch, core, motion, match_sharpness=True):
    """Make the redrawn eye look like the camera's own pixels: same colour, same softness."""
    if core.sum() < 30:
        return sharp
    a = cv2.cvtColor(np.clip(sharp, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    # match EACH eye on its own (side lighting: a shadowed eye must stay as dark as it really is)
    xs = np.arange(256)[None, :].repeat(64, 0)
    shift = np.zeros_like(a)
    for half in (xs < 128, xs >= 128):
        sel = core & half
        if sel.sum() < 15:
            continue
        d = b[sel].mean(0) - a[sel].mean(0)
        shift[half] = d * np.array([TUNE["l_match"], 1., 1.], np.float32)  # brightness, colour fully
    shift = cv2.GaussianBlur(shift, (0, 0), 6)  # no visible step between the two halves
    a += shift
    out = cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    if match_sharpness:  # never sharper than the camera; blur level re-chosen every 15 frames
        _SH["n"] += 1
        if _SH["s"] is None or _SH["n"] % 15 == 0:
            target = lap_var(patch, core)
            _SH["s"] = 2.0
            for s in (0., .5, .8, 1.1, 1.5, 2.0):
                cand = cv2.GaussianBlur(out, (0, 0), s) if s else out
                if lap_var(cand, core) <= target * 1.1:
                    _SH["s"] = s
                    break
        if _SH["s"]:
            out = cv2.GaussianBlur(out, (0, 0), _SH["s"])
    if motion > .05:  # camera smears during movement; match it
        out = cv2.GaussianBlur(out, (0, 0), .4 + 1.4 * motion)
    return out


def iris_anchor(img, lids, P, motion, blink):
    """Expert 'iris anchor': find the real iris in the redrawn eye and slide it the remaining way to the
    centre of the eye opening (= looking at the camera). Smoothed, small, masked to the eye opening."""
    g = TUNE["anchor"]
    H_, W_ = img.shape[:2]
    gray = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mapx, mapy = np.meshgrid(np.arange(W_, dtype=np.float32), np.arange(H_, dtype=np.float32))
    dx_tot = np.zeros((H_, W_), np.float32); dy_tot = np.zeros((H_, W_), np.float32)
    if P.anchor is None: P.anchor = np.zeros((2, 2), np.float32)
    for e in range(2):
        poly = lids[e * 6:(e + 1) * 6]
        m = np.zeros((H_, W_), np.uint8); cv2.fillPoly(m, [np.rint(poly).astype(np.int32)], 255)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
        if m.sum() < 30 or blink:
            P.anchor[e] *= .5; continue
        ys, xs = np.nonzero(m); v = gray[ys, xs]; w = v <= np.percentile(v, 30)
        iris = np.array([xs[w].mean(), ys[w].mean()], np.float32)
        centre = np.array([(poly[0, 0] + poly[3, 0]) / 2, (poly[[1, 2, 4, 5], 1].mean())], np.float32)
        want = np.clip((centre - iris) * g, -8, 8) * (1 - motion)
        P.anchor[e] = .6 * P.anchor[e] + .4 * want          # smooth: never jumps
        sx, sy = P.anchor[e]
        if abs(sx) + abs(sy) < .2: continue
        r = max(4., .35 * np.linalg.norm(poly[0] - poly[3]))  # ~iris size
        wgt = np.exp(-(((mapx - iris[0] - sx) ** 2 + (mapy - iris[1] - sy) ** 2) / (2 * r * r)))
        wgt *= cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
        dx_tot -= sx * wgt; dy_tot -= sy * wgt               # backward map: pull iris pixels to new spot
    if not dx_tot.any() and not dy_tot.any():
        return img
    return cv2.remap(img, mapx + dx_tot, mapy + dy_tot, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def restore(frame, patch, decoded, lids, p, H, polish=None, blink=False, motion=0.):
    eye = np.concatenate([p[36:48], np.ones((12, 1))], 1) @ H.T
    if np.any(np.abs(eye[:, 2]) < 1e-7):
        raise Bypass("point_at_infinity")
    original = eye[:, :2] / eye[:, 2:]
    redirected = np.stack([(lids[:12] + .5) * 256, (lids[12:] + .5) * 64], 1)
    mask = eye_mask(original) | eye_mask(redirected)
    pad = 16
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    padded = cv2.dilate(padded, KERNEL, iterations=3, borderType=cv2.BORDER_REPLICATE)
    P = polish if (polish is not None and polish.on) else None
    if P:  # wider, softer feather so the patch edge has no visible seam
        blurred = cv2.GaussianBlur(padded.astype(np.float64), (21, 21), 5.0, borderType=cv2.BORDER_REPLICATE)
    else:
        blurred = cv2.GaussianBlur(padded.astype(np.float64), (15, 15), 3.4, borderType=cv2.BORDER_REPLICATE)
    alpha = np.clip(blurred[pad:-pad, pad:-pad], 0, 255).astype(np.uint8).astype(np.float32) / 255
    corrected = (np.clip(decoded[::-1].transpose(1, 2, 0) * 255, 0, 255) + .5).astype(np.uint8)  # RGB->BGR
    sharp = cv2.filter2D(corrected, cv2.CV_32F, SHARPEN_SOFT if P else SHARPEN, borderType=cv2.BORDER_REPLICATE)
    if P:
        core = cv2.dilate(mask, KERNEL, iterations=1) > 0
        sharp = natural_match(sharp, patch, core, motion)
    raw = np.clip(np.floor(sharp + .5), 0, 255) - patch.astype(np.float32)
    if P:
        # 1) colour match: remove the decoder's average tint, measured on skin around the eyes
        ring = (alpha > .05) & ~core
        dc = raw[ring].mean(axis=0) if ring.sum() > 50 else np.zeros(3, np.float32)
        raw -= dc
        # 2) temporal steadiness in face-aligned patch space - only while still (no trail when moving)
        w = P.ema * (1 - motion) ** 2
        if P.prev is not None and not blink and w > .01:
            raw = (1 - w) * raw + w * P.prev
        P.prev = raw.copy()
        # 3) INSIDE the eye opening: full replacement (no ghost of the real iris at the eye corner
        #    on side glances), at camera-like sharpness + camera-like grain (no painted look).
        eye_src = cv2.filter2D(corrected, cv2.CV_32F, SHARPEN, borderType=cv2.BORDER_REPLICATE)
        region = core
        if TUNE["inner_match"]:
            inner = cv2.erode(mask, KERNEL, iterations=1) > 0
            if inner.sum() > 40: region = inner
        eye_src = natural_match(eye_src, patch, region, motion, match_sharpness=False)
        eye_src -= dc
        pf = patch.astype(np.float32)
        hp = pf - cv2.GaussianBlur(pf, (0, 0), 1.0)
        sel = ring if ring.sum() > 50 else core
        noise_sd = float(np.clip(hp[sel].std(), 0, 12))
        # grain that evolves slowly (like real sensor grain), not a fresh random pattern each frame
        fresh = np.random.normal(0, 1, (64, 256, 1)).astype(np.float32)
        c = TUNE["grain_corr"]
        P.noise = fresh if P.noise is None else c * P.noise + math.sqrt(1 - c * c) * fresh
        luma = P.noise * noise_sd * TUNE["eye_grain"]
        # camera-like crispness: unsharp mask on the model eye, plus the camera's own grain level
        if P.amt is None: P.amt = TUNE["eye_sharp"]
        eye_img = eye_src + P.amt * (eye_src - cv2.GaussianBlur(eye_src, (0, 0), 1.0))
        # steady eye while the head is still: average with the previous frames (off for blinks/moves)
        we = TUNE["eye_ema"] * (1 - motion) ** 2
        if TUNE["ema_lowfreq"]:
            lf = cv2.GaussianBlur(eye_img, (0, 0), 1.5); hf = eye_img - lf
            if P.prev_eye is not None and not blink and we > .01:
                lf = (1 - we) * lf + we * P.prev_eye
            P.prev_eye = lf.copy(); eye_img = lf + hf
        else:
            if P.prev_eye is not None and not blink and we > .01:
                eye_img = (1 - we) * eye_img + we * P.prev_eye
            P.prev_eye = eye_img.copy()
        if TUNE.get("anchor", 0) > 0:
            eye_img = iris_anchor(eye_img, redirected, P, motion, blink)
        eye_img = eye_img + luma
        wc = cv2.GaussianBlur(cv2.dilate(mask, KERNEL, iterations=1).astype(np.float32) / 255, (0, 0), TUNE["core_blur"])
        if TUNE.get("hybrid"):
            # replace fully ONLY where the eye really changed (old + new iris spots) -> no ghost there;
            # everywhere else keep the real camera pixels (+ small correction) -> natural texture/colour/size
            dif = np.abs(cv2.GaussianBlur(eye_src, (0, 0), 1.5) - cv2.GaussianBlur(patch.astype(np.float32), (0, 0), 1.5)).mean(2)
            chg = np.clip((dif - TUNE["hyb_t0"]) / TUNE["hyb_span"], 0, 1)
            k = int(TUNE["hyb_dilate"]) * 2 + 1
            chg = cv2.GaussianBlur(cv2.dilate(chg, np.ones((k, k), np.uint8)), (0, 0), 1.5)
            wc = wc * chg
        # 4) dead-zone on skin only: tiny differences are decoder noise -> keep real camera texture
        mag = np.abs(raw)
        raw = np.sign(raw) * np.maximum(mag - P.deadzone, 0)
    residual = raw * alpha[..., None]
    inv = np.linalg.inv(H)
    corners = np.array([[-1, -1, 1], [256, -1, 1], [256, 64, 1], [-1, 64, 1]], np.float64) @ inv.T
    if np.any(~np.isfinite(corners[:, 2])) or np.any(np.abs(corners[:, 2]) < 1e-8) or len(set(np.sign(corners[:, 2]))) > 1:
        raise Bypass("unbounded_eye_projection")
    xy = corners[:, :2] / corners[:, 2:]
    x0 = int(np.clip(np.floor(xy[:, 0].min()) - 2, 0, frame.shape[1])); y0 = int(np.clip(np.floor(xy[:, 1].min()) - 2, 0, frame.shape[0]))
    x1 = int(np.clip(np.ceil(xy[:, 0].max()) + 3, 0, frame.shape[1])); y1 = int(np.clip(np.ceil(xy[:, 1].max()) + 3, 0, frame.shape[0]))
    if x1 <= x0 or y1 <= y0:
        return
    local = inv.copy(); local[0] -= x0 * inv[2]; local[1] -= y0 * inv[2]
    warped = cv2.warpPerspective(residual, local, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    out = roi + warped
    if P:
        size = (x1 - x0, y1 - y0)
        we = cv2.warpPerspective(eye_img, local, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ww = cv2.warpPerspective(wc, local, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
        out = out * (1 - ww) + we * ww
        # auto-sharpness (closed loop) measured on the FINAL frame, exactly what viewers see:
        # keep the redrawn eye as crisp as the real eye in the current light
        em = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for a in (36, 42):
            cv2.fillPoly(em, [(p[a:a + 6] - [x0, y0]).astype(np.int32)], 255)
        em = cv2.erode(em, np.ones((3, 3), np.uint8)) > 0
        if em.sum() > 30:
            gi = cv2.cvtColor(np.clip(roi, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            go = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            real = float(cv2.Laplacian(gi, cv2.CV_32F)[em].var())
            if real > 1e-3:
                ratio = float(cv2.Laplacian(go, cv2.CV_32F)[em].var()) / real
                # calm controller: ~1 s average of the log-ratio, tiny rate-limited steps, sane range
                lr = math.log(max(ratio, 1e-3) / TUNE["sharp_target"])
                P.lr = lr if P.lr is None else .95 * P.lr + .05 * lr
                P.amt = float(np.clip(P.amt - np.clip(.05 * P.lr, -.02, .02), .3, 2.5))
    frame[y0:y1, x0:x1] = np.floor(np.clip(out, 0, 255) + .5).astype(np.uint8)


# ---------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, models, strength=1.0, profile="max", polish=True):
        self.models, self.strength, self.prof = models, strength, PROFILES[profile]
        self.polish = Polish(polish)
        self.reset()

    def reset(self):
        self.tracking, self.visible, self.vcount, self.size, self.prev = False, True, 0, None, None
        self.filter, self.features, self.last_box = OneEuro(), Features(self.prof), None
        self.last_raw, self.motion, self.last_t, self.k_s = None, 0., 0., None
        self.mix, self.mix_t = 1., None   # 1 = show the real eyes; fades to 0 (full lock) after a reset/bypass
        if hasattr(self, "polish"):
            self.polish.reset()
        self.status = "idle"

    def detect(self, frame):
        inp, t = letterbox(frame, 368, 208)
        feed = (inp.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        o = self.models.predict("face", {"input": feed})
        bbox, cov = o["output_bbox"].reshape(4, 13, 23), o["output_cov/Sigmoid"].reshape(13, 23)
        rects, weights = [], []
        for y, x in zip(*np.where(cov >= .1)):
            ax, ay = x * 16 + .5, y * 16 + .5
            x0, y0, x1, y1 = ax - bbox[0, y, x] * 35, ay - bbox[1, y, x] * 35, ax + bbox[2, y, x] * 35, ay + bbox[3, y, x] * 35
            if x1 > x0 and y1 > y0:
                rects.append((x0, y0, x1 - x0, y1 - y0)); weights.append(cov[y, x])
        if not rects:
            return None
        rects, weights = np.array(rects), np.array(weights)
        visited, clusters = np.zeros(len(rects), bool), []
        for s in range(len(rects)):
            if visited[s]:
                continue
            acc, tot = np.zeros(4), 0.
            for j in range(len(rects)):
                if visited[j]:
                    continue
                a, b = rects[s], rects[j]
                iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
                ov = iw * ih
                if j == s or 1 - ov / max(a[2] * a[3] + b[2] * b[3] - ov, 1e-20) < .45:
                    visited[j] = True; acc += b * weights[j]; tot += weights[j]
            if tot > 0:
                clusters.append(acc / tot)
        r = max(clusters, key=lambda c: c[2] * c[3])
        return ((r[0] - t[1]) / t[0], (r[1] - t[3]) / t[2], r[2] / t[0], r[3] / t[2])

    def process(self, frame):
        try:
            out = self._process(frame.copy())
            self.status = "corrected"
            # second half of a fade: swap pixels to the real eyes only once the drawn gaze already matches them
            a = float(np.clip(2 * self.mix - 1, 0, 1)) if (self.polish.on and TUNE["soft_handover"]) else 0.
            if a > .01:
                out = cv2.addWeighted(frame, a, out, 1 - a, 0)
            return out
        except Bypass as e:
            self.status = f"bypass:{e}"
            self.polish.reset(); self.mix = 1.   # come back gradually, never pop in
            return frame

    def _process(self, frame):
        if self.size != frame.shape[:2]:
            self.reset(); self.size = frame.shape[:2]
        H_, W_ = frame.shape[:2]
        if not self.tracking:
            box = self.detect(frame)
            if box is None:
                raise Bypass("no_face")
            crop = square(box, .2)
        else:
            x0, y0 = self.prev.min(0); x1, y1 = self.prev.max(0)
            h = (y1 - y0) * 1.2
            crop = square((x0, max(y1 - h, 0), x1 - x0, h), .3)
        if crop is None or crop[2] < 2 or crop[2] > 8192:
            self.tracking = False; raise Bypass("invalid_face_box")
        cx, cy, cw, ch = crop
        rx0, ry0, rx1, ry1 = max(cx, 0), max(cy, 0), min(cx + cw, W_), min(cy + ch, H_)
        if rx1 <= rx0 or ry1 <= ry0:
            self.tracking = False; raise Bypass("face_outside_frame")
        face = np.zeros((ch, cw, 3), np.uint8)
        face[ry0 - cy:ry1 - cy, rx0 - cx:rx1 - cx] = frame[ry0:ry1, rx0:rx1]
        inp, t = letterbox(face, 160, 160)
        gray = cv2.cvtColor(inp.astype(np.float32), cv2.COLOR_BGR2GRAY)
        kpts, conf = self.models.landmarks(gray)
        pts = np.stack([(kpts[:68] - t[1]) / t[0] + cx, (kpts[68:] - t[3]) / t[2] + cy], 1).astype(np.float32)
        cmean = float(conf.mean())
        raw_pts = pts.copy()
        pts = self.filter(pts)
        if self.polish.on:
            # HEAD speed only (jaw + nose: they don't move when only the eyes move), in
            # inter-ocular distances per SECOND so it behaves the same at any frame rate
            now = time.perf_counter()
            iod = max(float(np.linalg.norm(raw_pts[36:42].mean(0) - raw_pts[42:48].mean(0))), 1.)
            rig = RIGID_IDX
            if self.last_raw is None:
                speed, dt = 0., 1 / 30
            else:
                dt = min(max(now - self.last_t, 1 / 120), .25)
                speed = float(np.linalg.norm(raw_pts[rig] - self.last_raw[rig], axis=1).mean()) / iod / dt
            self.last_raw, self.last_t = raw_pts, now
            # no smoothing lag while the head moves: follow raw landmarks; keep smoothing while still
            follow = float(np.clip((speed - TUNE["follow_start"]) / TUNE["follow_span"], 0, 1))
            pts = (pts + follow * (raw_pts - pts)).astype(np.float32)
            self.filter.prev = pts.copy()
            m = float(np.clip((speed - TUNE["motion_start"]) / TUNE["motion_span"], 0, 1))
            self.motion = max(m, self.motion * (.82 ** (dt * 30)))  # fast attack, ~200 ms release
        self.tracking = cmean >= .15
        if self.tracking:
            self.prev = pts
        if cmean <= .15:
            raise Bypass("landmark_confidence")
        try:
            H, head, depth = geometry(pts, W_, H_)
        except Bypass:
            self.tracking = False; self.filter = OneEuro(); raise
        ec = conf[EYE_IDX]
        visible = ec.min() >= .1 and ec.mean() >= .2 and abs(head[0]) <= math.radians(self.prof["head_pitch_max"]) and abs(head[1]) < math.radians(self.prof["head_yaw_max"]) and depth < 1500
        if visible == self.visible:
            self.vcount = min(self.vcount + 1, 5)
        elif self.vcount < 1:
            self.visible, self.vcount = visible, 5
        else:
            self.vcount -= 1
        if not self.visible or int(pts[:, 1].min()) < 0:
            raise Bypass("eyes_or_head_out_of_range")
        patch = cv2.warpPerspective(frame, H, (256, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rgb = (patch[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None]
        enc = self.models.predict("encoder", {"input_image": np.ascontiguousarray(rgb)})
        emb, labels = enc["embeddings_flat"].reshape(1, 1344).astype(np.float32), enc["pseudo_labels_flat"].reshape(1, 12).astype(np.float32)
        goal = self.features.target(labels[0], pts, head)
        # strength 1 = full lock (Locked Gaze default); lower keeps part of the real gaze
        goal = goal + (1 - self.strength) * (labels[0, 10:12] - goal)
        if self.polish.on:
            # OVERDRIVE: the encoder under-estimates how far the eyes look away (sees ~6 deg for ~20 deg),
            # so the decoder only rotates part-way. Ask for a proportionally bigger rotation.
            src = labels[0, 10:12]
            od = np.array([TUNE["od_pitch"], TUNE["od_yaw"]], np.float32)
            goal = (src + od * (goal - src)).astype(np.float32)
        if self.polish.on and not TUNE["soft_handover"] and self.motion > 0:
            # live behaviour: during fast head moves ease the GAZE toward the real one (one iris, never a double image)
            goal = goal + .4 * self.motion * (labels[0, 10:12] - goal)
        if self.polish.on and TUNE["soft_handover"]:
            # SOFT HAND-OVER (experimental, off until it passes a real fast-turn recording) to the real eyes during fast head moves, near the head-angle limit and after a bypass:
            # first half of the fade moves the drawn gaze to the real gaze, second half swaps pixels (process()).
            now = time.perf_counter(); dt = 1 / 30 if self.mix_t is None else min(max(now - self.mix_t, 1 / 120), .25); self.mix_t = now
            span = TUNE["edge_span"]
            edge = max(float(np.clip((math.degrees(abs(head[1])) - (self.prof["head_yaw_max"] - span)) / (span - 1), 0, 1)),
                       float(np.clip((math.degrees(abs(head[0])) - (self.prof["head_pitch_max"] - span)) / (span - 1), 0, 1)))
            want = max(min(1., TUNE["motion_mix"] * self.motion), edge)
            self.mix = want if want > self.mix else max(want, self.mix - dt / TUNE["fade_in_s"])
            g = min(1., 2 * self.mix)
            if g > 0:
                goal = goal + g * (labels[0, 10:12] - goal)
        dec = self.models.predict("decoder", {"embeddings_flat": emb, "pseudo_labels_flat": labels,
                                              "gaze_por": goal.reshape(1, 2).astype(np.float32)})
        if self.polish.on:
            # keep natural eye size: compare the model's eyelids at the redirected gaze with the
            # model's own eyelids at the person's real gaze (same convention -> pure redirection effect)
            def lid_ap(d):
                l = d["gaze_landmarks"].reshape(24)
                return eye_aperture(np.stack([(l[:12] + .5) * 256, (l[12:] + .5) * 64], 1))
            base = self.models.predict("decoder", {"embeddings_flat": emb, "pseudo_labels_flat": labels,
                                                   "gaze_por": labels[:, 10:12].copy()})
            ratio = lid_ap(dec) / max(lid_ap(base), 1e-6)
            self.last_ratio = ratio
            # smooth eye-size limit: no on/off switching (that made the eyes pulse)
            k = float(np.clip((.15 if ratio > 1 else .13) / max(abs(ratio - 1), 1e-6), 0, 1)) if TUNE.get("size_cap", True) else 1.
            self.k_s = k if getattr(self, "k_s", None) is None else .85 * self.k_s + .15 * k
            k = self.k_s; self.diag_k = k
            if k < .995:
                goal = goal.copy(); goal[0] = labels[0, 10] + k * (goal[0] - labels[0, 10])
                dec = self.models.predict("decoder", {"embeddings_flat": emb, "pseudo_labels_flat": labels,
                                                      "gaze_por": goal.reshape(1, 2).astype(np.float32)})
        restore(frame, patch, dec["gaze_redirected_image"].reshape(3, 64, 256), dec["gaze_landmarks"].reshape(24), pts, H,
                self.polish, self.features.blink, self.motion if self.polish.on else 0.)
        return frame


# ---------------------------------------------------------------- CLI
def find_real_camera(max_index=4):
    """OpenCV indices don't match macOS names; the idle OBS Virtual Camera sends a perfectly
    static frame, while a real sensor always has noise. Return the first live camera index."""
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            continue
        frames = []
        for _ in range(15):
            ok, f = cap.read()
            if ok:
                frames.append(f.astype(np.int16))
        cap.release()
        if len(frames) >= 5 and max(np.abs(frames[-1] - frames[j]).max() for j in range(len(frames) - 1)) > 8:
            return i
    sys.exit("No live camera found (is the lid open / camera permission granted to Terminal?)")


def open_camera(index, w=1280, h=720):
    if index < 0:
        index = find_real_camera()
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h); cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        sys.exit("Cannot open camera (check System Settings > Privacy & Security > Camera for Terminal)")
    return cap


def start_stream_server(port):
    """Tiny MJPEG server: Windows OBS -> Browser Source -> http://MAC_IP:port/ -> OBS Virtual Camera."""
    import threading
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    state = {"jpg": None, "cond": threading.Condition(), "clients": 0}
    page = (b"<html><body style='margin:0;background:#000;overflow:hidden'>"
            b"<img src='/stream.mjpg' style='width:100vw;height:100vh;object-fit:contain'></body></html>")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache"); self.end_headers()
                state["clients"] += 1
                try:
                    while True:
                        with state["cond"]:
                            state["cond"].wait(timeout=1.0); jpg = state["jpg"]
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    state["clients"] -= 1
            else:
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(page)

    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return state


def cmd_run(a):
    pipe = Pipeline(Models(), a.strength, a.profile, a.polish == "on")
    cap = open_camera(a.camera)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera returned no frames")
    h, w = frame.shape[:2]
    cam = None
    if not a.no_virtual:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(w, h, 30, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
        print(f"eyelock: publishing {w}x{h} to {cam.device}", flush=True)
    import threading
    latest = {"f": None, "id": 0}
    def reader():  # keep grabbing so processing never waits for the camera
        while True:
            ok_, fr = cap.read()
            if ok_:
                latest["f"], latest["id"] = fr, latest["id"] + 1
    threading.Thread(target=reader, daemon=True).start()
    stream = None
    if a.http:
        stream = start_stream_server(a.http)
        print(f"eyelock: streaming corrected video at http://<this-mac-ip>:{a.http}/  (for OBS Browser Source on Windows)", flush=True)
    n, t0, stats, seen = 0, time.time(), {}, 0
    while True:
        if latest["id"] == seen:
            time.sleep(.002)
            continue
        seen, frame = latest["id"], latest["f"]
        out = pipe.process(frame)
        stats[pipe.status] = stats.get(pipe.status, 0) + 1
        if cam:
            cam.send(out)
        if stream is not None and stream["clients"] > 0:
            ok_, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok_:
                with stream["cond"]:
                    stream["jpg"] = jpg.tobytes(); stream["cond"].notify_all()
        if a.preview:
            cv2.imshow("eyelock  (left: original | right: corrected)  q=quit", np.hstack([frame, out])[::2, ::2])
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
        if time.time() - t0 >= 5:
            print(f"fps {n / (time.time() - t0):.1f}  " + "  ".join(f"{k}:{v}" for k, v in stats.items()), flush=True)
            n, t0, stats = 0, time.time(), {}
        if a.seconds and time.time() - a._start > a.seconds:
            break


def cmd_serve(a):
    """Engine server for a remote camera (e.g. Windows): receive JPEG frames over TCP, return corrected JPEGs.
    Protocol per frame, both directions: 4-byte big-endian length + JPEG bytes."""
    import socket, struct
    pipe = Pipeline(Models(), a.strength, a.profile, a.polish == "on")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", a.port)); srv.listen(1)
    print(f"eyelock: engine ready, waiting for the remote camera on port {a.port}", flush=True)

    def recv_exact(c, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = c.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return bytes(buf)

    while True:
        try:
            conn, addr = srv.accept()
        except OSError as e:
            print(f"eyelock: accept failed ({e}), still waiting", flush=True); time.sleep(.5); continue
        try:   # a peer that already hung up makes this fail on macOS (EINVAL) - never let it kill the engine
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        print(f"eyelock: remote camera connected from {addr[0]}", flush=True)
        pipe.reset(); n, t0, stats = 0, time.time(), {}
        try:
            while True:
                size = struct.unpack(">I", recv_exact(conn, 4))[0]
                frame = cv2.imdecode(np.frombuffer(recv_exact(conn, size), np.uint8), cv2.IMREAD_COLOR)
                try:
                    out = pipe.process(frame) if frame is not None else frame
                except Exception as e:   # any pipeline error: send the plain frame, keep the meeting going
                    out = frame; pipe.status = f"error:{type(e).__name__}"; pipe.reset()
                if out is None:   # undecodable frame: repeat the last good one (the client expects one reply per frame)
                    out = getattr(cmd_serve, "_last_out", None)
                    if out is None: out = np.zeros((720, 1280, 3), np.uint8)
                cmd_serve._last_out = out
                stats[pipe.status] = stats.get(pipe.status, 0) + 1
                # test recording of the REMOTE camera: touch <project>/RECORD_REMOTE to save the next 30 s
                root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..") if True else os.path.dirname(os.path.abspath(__file__))
                trig = os.path.join(root, "RECORD_REMOTE")
                if frame is not None and os.path.exists(trig):
                    rec = getattr(cmd_serve, "_rec", None)
                    if rec is None:
                        name = (open(trig).read().strip() or "recwin2").replace("/", "_")   # folder name = file content
                        d = os.path.join(root, "testset", name); os.makedirs(d, exist_ok=True)
                        rec = cmd_serve._rec = dict(d=d, t0=time.time(), ts=[], i=0)
                        print("eyelock: recording remote camera for 30 s", flush=True)
                    cv2.imwrite(os.path.join(rec["d"], f"{rec['i']:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
                    rec["ts"].append(time.time() - rec["t0"]); rec["i"] += 1
                    if time.time() - rec["t0"] >= 30:
                        import json
                        json.dump(rec["ts"], open(os.path.join(rec["d"], "timestamps.json"), "w"))
                        os.remove(trig); cmd_serve._rec = None
                        print(f"eyelock: recording done ({rec['i']} frames)", flush=True)
                if frame is not None and time.time() - getattr(cmd_serve, "_snap", 0) > 3:  # what the remote camera sees
                    cmd_serve._snap = time.time()
                    cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "remote_last.jpg"), np.hstack([frame, out]))
                ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
                data = jpg.tobytes()
                conn.sendall(struct.pack(">I", len(data)) + data)
                n += 1
                if time.time() - t0 >= 5:
                    print(f"fps {n / (time.time() - t0):.1f}  " + "  ".join(f"{k}:{v}" for k, v in stats.items()), flush=True)
                    n, t0, stats = 0, time.time(), {}
        except (ConnectionError, OSError, struct.error):
            print("eyelock: remote camera disconnected", flush=True)
        except Exception as e:
            print(f"eyelock: connection error {type(e).__name__}: {e} - waiting for reconnect", flush=True)
        finally:
            try: conn.close()
            except OSError: pass


def cmd_image(a):
    pipe = Pipeline(Models(), a.strength, a.profile, a.polish == "on")
    img = cv2.imread(a.input)
    out = img
    for _ in range(8):  # let smoothing/gating settle on a still image
        out = pipe.process(img)
    print(pipe.status)
    cv2.imwrite(a.output, np.hstack([img, out]) if a.side_by_side else out)


def cmd_bench(a):
    m = Models()
    tests = {"face": {"input": np.random.rand(1, 3, 208, 368).astype(np.float32)},
             "landmarks": {"input": (np.random.rand(1, 1, 160, 160) * 255).astype(np.float32)},
             "encoder": {"input_image": np.random.rand(1, 3, 64, 256).astype(np.float32)}}
    e = m.predict("encoder", tests["encoder"])
    tests["decoder"] = {"embeddings_flat": e["embeddings_flat"].reshape(1, 1344).astype(np.float32),
                        "pseudo_labels_flat": e["pseudo_labels_flat"].reshape(1, 12).astype(np.float32),
                        "gaze_por": np.zeros((1, 2), np.float32)}
    for k, inp in tests.items():
        for _ in range(3):
            m.predict(k, inp)
        t = time.perf_counter(); N = 30
        for _ in range(N):
            m.predict(k, inp)
        print(f"{k:10s} {(time.perf_counter() - t) / N * 1000:6.2f} ms")
    g = (np.random.rand(160, 160) * 255).astype(np.float32)
    t = time.perf_counter()
    for _ in range(20):
        m.landmarks(g)
    print(f"{'lm+head':10s} {(time.perf_counter() - t) / 20 * 1000:6.2f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--camera", type=int, default=-1, help="OpenCV index; -1 = auto-pick the real camera"); r.add_argument("--strength", type=float, default=1.0)
    r.add_argument("--profile", choices=list(PROFILES), default="max"); r.add_argument("--http", type=int, default=0, help="also stream corrected video on this port (e.g. 8765)"); r.add_argument("--polish", choices=["on", "off"], default="on"); r.add_argument("--preview", action="store_true"); r.add_argument("--no-virtual", action="store_true"); r.add_argument("--seconds", type=float, default=0)
    i = sub.add_parser("image"); i.add_argument("input"); i.add_argument("output"); i.add_argument("--strength", type=float, default=1.0)
    i.add_argument("--side-by-side", action="store_true"); i.add_argument("--profile", choices=list(PROFILES), default="max"); i.add_argument("--polish", choices=["on", "off"], default="on")
    sub.add_parser("bench")
    sv = sub.add_parser("serve"); sv.add_argument("--port", type=int, default=8766); sv.add_argument("--strength", type=float, default=1.0)
    sv.add_argument("--profile", choices=list(PROFILES), default="max"); sv.add_argument("--polish", choices=["on", "off"], default="on")
    sv.add_argument("--quality", type=int, default=85)
    a = ap.parse_args(); a._start = time.time()
    {"run": cmd_run, "image": cmd_image, "bench": cmd_bench, "serve": cmd_serve}[a.cmd](a)


if __name__ == "__main__":
    main()

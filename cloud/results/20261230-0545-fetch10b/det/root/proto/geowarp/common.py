# GeoWarp prototype core: judges, landmarks, eye-local frame, sub-pixel limbus fit, geometric backward warp.
# All geometry runs in the GazeNeRF-normalised 512 crop (f=1400, 680 mm) used by train/lp_teacher/*.
import os, math, time
import numpy as np, cv2, onnxruntime as ort
from scipy.ndimage import map_coordinates

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"{R}/logs/geowarp"; os.makedirs(OUT, exist_ok=True)

# ---------------- judges (copied from lp_solve.py / lp_truth.py, identical protocol) ----------------
J1 = ort.InferenceSession(f"{R}/benchdata/eth_xgaze_resnet18.onnx", providers=["CPUExecutionProvider"])
J2 = ort.InferenceSession(f"{R}/benchdata/resnet18_gaze.onnx", providers=["CPUExecutionProvider"])
CROP = int(round(224 / ((960 / 600) / (1400 / 680))))


def judge1(rgb):  # degrees (pitch, yaw)
    o = (512 - CROP) // 2; f = cv2.resize(rgb[o:o + CROP, o:o + CROP], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return np.degrees(J1.run(None, {"image": ((f - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)})[0][0])


def judge2(rgb):
    x = cv2.resize(rgb[96:416, 96:416], (448, 448)).astype(np.float32) / 255
    x = ((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)
    yl, pl = J2.run(None, {J2.get_inputs()[0].name: x})
    dec = lambda l: float((np.exp(l - l.max()) / np.exp(l - l.max()).sum() * np.arange(90)).sum() * 4 - 180)
    return np.array([dec(pl[0]), dec(yl[0])])


# ---------------- data ----------------
def load_truth():
    T = np.load(f"{R}/logs/lp_truth/crops.npz", allow_pickle=True)
    img = lambda i: cv2.cvtColor(cv2.imdecode(np.frombuffer(T["jpg"][i], np.uint8), 1), cv2.COLOR_BGR2RGB)
    return T, img


KS = [0, 4, 7, 8, 12, 15, 16, 20, 23, 32, 36, 39]   # the 12 dots1 frames of lp_truth.py

# ---------------- landmarks ----------------
_LMK = {}


def landmarker(mode="image"):
    if mode not in _LMK:
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        rm = vision.RunningMode.IMAGE if mode == "image" else vision.RunningMode.VIDEO
        _LMK[mode] = (mp, vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=f"{R}/benchdata/face_landmarker.task"), running_mode=rm, num_faces=1)))
    return _LMK[mode]


def landmarks(rgb, mode="image", ts=0):
    mp, L = landmarker(mode); im = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    r = L.detect(im) if mode == "image" else L.detect_for_video(im, ts)
    if not r.face_landmarks: return None
    H, W = rgb.shape[:2]
    return np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]], np.float64)


# eye index sets, ordered image-left -> image-right. Eye 0 = image-left (subject's right), eye 1 = image-right.
EYES = [dict(c=(33, 133), up=[33, 246, 161, 160, 159, 158, 157, 173, 133], lo=[33, 7, 163, 144, 145, 153, 154, 155, 133], iris=468),
        dict(c=(362, 263), up=[362, 398, 384, 385, 386, 387, 388, 466, 263], lo=[362, 382, 381, 380, 374, 373, 390, 249, 263], iris=473)]


class EyeObs:
    """Per-eye landmark observation in crop pixels."""
    def __init__(s, p, e):
        d = EYES[e]; s.p0, s.p1 = p[d["c"][0]], p[d["c"][1]]
        s.m = (s.p0 + s.p1) / 2; v = s.p1 - s.p0; s.s = np.linalg.norm(v); s.ex = v / s.s; s.ey = np.array([-s.ex[1], s.ex[0]])
        s.up = p[d["up"]]; s.lo = p[d["lo"]]; s.iris_mp = p[d["iris"]]
        s.r_mp = float(np.linalg.norm(p[d["iris"] + 1:d["iris"] + 5] - p[d["iris"]], axis=1).mean())

    def to_local(s, q): q = np.asarray(q) - s.m; return np.stack([q @ s.ex, q @ s.ey], -1) / s.s
    def to_img(s, l): l = np.asarray(l); return s.m + s.s * (l[..., :1] * s.ex + l[..., 1:2] * s.ey)

    def lid_y(s, x, which):  # lid margin y (image) as function of image x, via the contour polyline
        c = s.up if which == "up" else s.lo; o = np.argsort(c[:, 0])
        return np.interp(x, c[o, 0], c[o, 1])


# ---------------- sub-pixel limbus fit ----------------
def limbus_fit(gray_blur, ob, c0, rho, fixed_r=True, n_side=20, half=60, full=True):
    """Rays on the lateral arcs; strongest dark->bright edge per ray with parabola refinement;
    Gauss-Newton (Huber) on circle centre (fixed radius) or centre+radius. Returns c, r, n_edges, rms."""
    ang = np.radians(np.arange(0, 360, 7.5)) if full else np.radians(np.r_[np.linspace(-half, half, n_side), 180 + np.linspace(-half, half, n_side)])
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    rr = np.arange(0.55, 1.55, 0.25 / rho) * rho
    pts = c0[None, None] + dirs[:, None] * rr[None, :, None]                      # (rays, samples, 2)
    I = map_coordinates(gray_blur, [pts[..., 1].ravel(), pts[..., 0].ravel()], order=1, mode="nearest").reshape(pts.shape[:2])
    g = np.diff(I, axis=1)
    k = np.argmax(g[:, 1:-1], 1) + 1
    gm, g0, gp = g[np.arange(len(k)), k - 1], g[np.arange(len(k)), k], g[np.arange(len(k)), k + 1]
    den = gm - 2 * g0 + gp; den = np.where(np.abs(den) > 1e-6, den, 1.0); dl = ((gm - gp) / (2 * den)).clip(-.5, .5)
    rad = (rr[k] + rr[k + 1]) / 2 + dl * (rr[1] - rr[0])
    E = c0 + dirs * rad[:, None]
    ok = g0 > 0.4 * np.median(np.abs(g0[g0 > 0])) if (g0 > 0).any() else np.zeros(len(k), bool)
    # keep edge points safely inside the lids
    yu, yl = ob.lid_y(E[:, 0], "up"), ob.lid_y(E[:, 0], "lo")
    ok &= (E[:, 1] > yu + 1.5) & (E[:, 1] < yl - 1.5)
    E = E[ok]
    if len(E) < 6: return c0.copy(), rho, len(E), 9.9
    c, r = c0.astype(float).copy(), float(rho)
    for _ in range(6):
        d = E - c; n = np.linalg.norm(d, axis=1); res = n - r; u = d / n[:, None]
        sc = 1.4826 * np.median(np.abs(res)) + 0.1; w = np.where(np.abs(res) < 1.5 * sc, 1, 1.5 * sc / np.abs(res))
        J = -u if fixed_r else np.c_[-u, -np.ones(len(u))]
        st = np.linalg.lstsq(J * np.sqrt(w)[:, None], -res * np.sqrt(w), rcond=None)[0]
        c += st[:2]
        if not fixed_r: r += st[2]
    res = np.linalg.norm(E - c, axis=1) - r
    if not np.all(np.isfinite(c)) or np.linalg.norm(c - c0) > 0.5 * rho or not (0.7 * rho < r < 1.3 * rho):
        return c0.copy(), rho, 0, 9.9
    return c, r, len(E), float(np.sqrt(np.mean(res ** 2)))


METHOD = os.environ.get("GW_IRIS", "mix")   # mp | ref | mix (mean of MediaPipe and refined)


def observe(rgb, p, rho=None, method=None):
    """Both eyes: EyeObs + refined iris centre (and free radius if rho None)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
    out = []
    for e in range(2):
        ob = EyeObs(p, e); r0 = rho[e] if rho is not None else ob.r_mp
        c, r, n, rms = limbus_fit(gray, ob, ob.iris_mp, r0, fixed_r=False)          # free fit to estimate
        if rho is not None:
            c, r, n, rms = limbus_fit(gray, ob, c, rho[e], fixed_r=True); c, r, n, rms = limbus_fit(gray, ob, c, rho[e], fixed_r=True)
        method = method or METHOD
        ob.c_ref, ob.r, ob.n, ob.rms = c, r, n, rms
        ob.c = {"mp": ob.iris_mp, "ref": c, "mix": (c + ob.iris_mp) / 2}[method] if n >= 8 else ob.iris_mp
        out.append(ob)
    return out


# ---------------- geometric warp ----------------
def warp_eye(rgb, ob, c, c_t, user, e, lids=True, fill=True, stats=None):
    """Backward warp of one eye: iris disc translation + sclera sphere rotation about p_E + lid skin map.
    c = current iris centre, c_t = target iris centre (image px). Returns map_x, map_y (ROI), invalid mask, ROI box."""
    rho_i, rho_rot = user["rho"][e], user["rho_rot"][e]; rho_s = 2.03 * rho_i
    p_E = c_t - user["kappa_px"][e]                         # eyeball centre: camera-look iris sits at p_E + kappa
    d = c_t - c                                             # requested iris shift (px)
    dy = -d[1]                                              # >0 = iris moves up
    x0, x1 = ob.p0[0], ob.p1[0]; s = ob.s
    H_u, H_l = 0.55 * s, 0.35 * s
    ytop = int(min(ob.up[:, 1].min(), (ob.up[:, 1].min() - abs(dy) * 1.2)) - H_u - 3); ybot = int(ob.lo[:, 1].max() + H_l + 3)
    xa, xb = int(x0 - 4), int(x1 + 5)
    X, Y = np.meshgrid(np.arange(xa, xb, dtype=np.float64), np.arange(ytop, ybot, dtype=np.float64))
    xn = ((X - (x0 + x1) / 2) / ((x1 - x0) / 2)).clip(-1, 1); prof = 1 - xn ** 2       # 0 at canthi
    yu, yl = ob.lid_y(X[0], "up")[None], ob.lid_y(X[0], "lo")[None]
    b_u, b_l = (user["b_u"], user["b_l"]) if lids else (0., 0.)
    LM = user.get("lid_model") if lids else None
    if LM is not None and user.get("use_lid_model", True):
        # data-driven: each contour point moves by B . (iris shift in eye-local px), fitted on the user's dot sweep
        B = np.asarray(LM["lid_B"][e]); dl = np.array([d @ ob.ex, d @ ob.ey])                      # (2,18,2)
        mv = (dl[0] * B[0] + dl[1] * B[1]) * user.get("lid_gain", 1.0)                             # (18,2) local px
        mvi = mv[:, :1] * ob.ex + mv[:, 1:] * ob.ey; mvi[[0, 8, 9, 17]] = 0                       # canthi fixed
        nu, nl = ob.up + mvi[:9], ob.lo + mvi[9:]
        o1, o2 = np.argsort(nu[:, 0]), np.argsort(nl[:, 0])
        yu_t = np.interp(X[0], nu[o1, 0], nu[o1, 1])[None]; yl_t = np.interp(X[0], nl[o2, 0], nl[o2, 1])[None]
    else:
        yu_t = yu - b_u * dy * prof; yl_t = yl - b_l * dy * prof                           # new margins
    SX, SY = X.copy(), Y.copy(); inv = np.zeros(X.shape, bool); kind = np.zeros(X.shape, np.int8)
    # (c) upper lid skin
    Yt = yu - H_u; m = (Y < yu_t) & (Y >= Yt)
    sc = (yu - Yt) / np.maximum(yu_t - Yt, 1e-3)
    SY = np.where(m, Yt + (Y - Yt) * sc, SY)
    # lower lid skin
    Yb = yl + H_l; m = (Y > yl_t) & (Y <= Yb)
    scl = (Yb - yl) / np.maximum(Yb - yl_t, 1e-3)
    SY = np.where(m, Yb - (Yb - Y) * scl, SY)
    # (a)+(b) inside the new fissure
    fis = (Y >= yu_t) & (Y <= yl_t)
    # rotation o -> o_t about p_E
    o_xy = (c - p_E) / rho_rot; o = np.r_[o_xy, -math.sqrt(max(1 - o_xy @ o_xy, 1e-6))]
    ot_xy = (c_t - p_E) / rho_rot; ot = np.r_[ot_xy, -math.sqrt(max(1 - ot_xy @ ot_xy, 1e-6))]
    ax = np.cross(o, ot); sa = np.linalg.norm(ax); ca = float(o @ ot)
    if sa > 1e-9:
        k = ax / sa; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); Rd = np.eye(3) + sa * Kx + (1 - ca) * Kx @ Kx
    else:
        Rd = np.eye(3)
    ux, uy = (X - p_E[0]) / rho_s, (Y - p_E[1]) / rho_s; u2 = ux ** 2 + uy ** 2; insph = u2 < 1
    n = np.stack([ux, uy, -np.sqrt(np.clip(1 - u2, 0, 1))], -1); ns = n @ Rd                      # R^T n (row-vector form)
    sph = fis & insph
    # back-facing after the inverse rotation: clamp to the front-facing rim instead of painting (that region sits near the canthi)
    nz = np.minimum(ns[..., 2], -0.15); nxy = ns[..., :2] * (np.sqrt(np.clip(1 - nz ** 2, 0, 1)) / np.maximum(np.linalg.norm(ns[..., :2], axis=-1), 1e-6))[..., None]
    nxy = np.where((ns[..., 2] > -0.15)[..., None], nxy, ns[..., :2])
    SX = np.where(sph, p_E[0] + rho_s * nxy[..., 0], SX); SY = np.where(sph, p_E[1] + rho_s * nxy[..., 1], SY)
    iris = fis & ((X - c_t[0]) ** 2 + (Y - c_t[1]) ** 2 <= (rho_i + 0.5) ** 2)
    SX = np.where(iris, X - d[0], SX); SY = np.where(iris, Y - d[1], SY); kind[iris] = 1
    scl_px = sph & ~iris; kind[scl_px] = 2
    # taper the in-fissure displacement to zero over TAPER px at the new margins (continuous field; MediaPipe lids are ~1 px off)
    wt = np.clip(np.minimum(Y - yu_t, yl_t - Y) / TAPER, 0, 1); wt = wt * wt * (3 - 2 * wt)
    SX = np.where(fis, X + wt * (SX - X), SX); SY = np.where(fis, Y + wt * (SY - Y), SY)
    # (d) validity: source inside source fissure; sclera source outside source iris
    syu, syl = ob.lid_y(SX, "up"), ob.lid_y(SX, "lo")
    # disoccluded only if the source lands over a lid AND deeper into it than the output pixel sits relative to its new margin
    # (pixels that barely move stay valid: MediaPipe lid contours are only ~1 px accurate)
    du_o, du_s = Y - yu_t, SY - syu; dl_o, dl_s = yl_t - Y, syl - SY
    inv |= fis & (((du_s < 0.3) & (du_s < du_o - 0.6)) | ((dl_s < 0.3) & (dl_s < dl_o - 0.6))) & (prof > 0.05)
    inv |= scl_px & ((SX - c[0]) ** 2 + (SY - c[1]) ** 2 < (rho_i - 0.3) ** 2)
    inv &= wt > 0.5
    if stats is not None: stats.update(invalid_px=int(inv.sum()), fissure_px=int(fis.sum()), dy=float(dy), dx=float(d[0]))
    return SX.astype(np.float32), SY.astype(np.float32), inv, kind, (xa, ytop, xb, ybot)


def find_glint(src, ob):
    """Brightest small blob inside the visible iris (screen/room reflection). Returns centre, radius or None."""
    x0, y0 = int(ob.c[0] - ob.r), int(ob.c[1] - ob.r); x1, y1 = int(ob.c[0] + ob.r) + 1, int(ob.c[1] + ob.r) + 1
    P_ = src[y0:y1, x0:x1].mean(2); Xg, Yg = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    inside = ((Xg - ob.c[0]) ** 2 + (Yg - ob.c[1]) ** 2 < (0.85 * ob.r) ** 2) & (Yg > ob.lid_y(Xg, "up") + 1) & (Yg < ob.lid_y(Xg, "lo") - 1)
    if inside.sum() < 20: return None
    v = P_[inside]; thr = np.median(v) + max(3 * 1.4826 * np.median(np.abs(v - np.median(v))), 25)
    m = inside & (P_ > thr)
    if m.sum() == 0 or m.sum() > 30: return None
    w = (P_ - thr).clip(0) * m
    return np.array([(w * Xg).sum() / w.sum(), (w * Yg).sum() / w.sum()]), 2.5


GLINT = float(os.environ.get("GW_GLINT", "0.5"))
TAPER = float(os.environ.get("GW_TAPER", "1.5"))     # glint moves this fraction of the iris shift (1.0 = moves with iris)


def apply(rgb, obs, targets, user, lids=True, fill=True, stats=None, glint=None):
    glint = GLINT if glint is None else glint
    out = rgb.copy(); src = rgb.astype(np.float32)
    for e, ob in enumerate(obs):
        st = {}
        SX, SY, inv, kind, (xa, ya, xb, yb) = warp_eye(rgb, ob, ob.c, targets[e], user, e, lids, fill, st)
        if stats is not None: stats.append(st)
        w = cv2.remap(src, SX, SY, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).clip(0, 255)
        if fill and inv.any():
            # iris holes: vertical mirror about the source iris centre; sclera holes: robust sclera colour of this eye
            Xg, Yg = np.meshgrid(np.arange(xa, xb), np.arange(ya, yb))
            ii = inv & (kind == 1)
            if ii.any():
                mx = (2 * ob.c[0] - SX).astype(np.float32); my = (2 * ob.c[1] - SY).astype(np.float32)
                mir = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); w[ii] = mir[ii]
            si = inv & (kind != 1)
            if si.any():
                yu, yl = ob.lid_y(Xg, "up"), ob.lid_y(Xg, "lo")
                sm = (Yg > yu + 1) & (Yg < yl - 1) & ((Xg - ob.c[0]) ** 2 + (Yg - ob.c[1]) ** 2 > (ob.r + 2) ** 2)
                patch = src[ya:yb, xa:xb]
                if sm.sum() > 10:
                    col = np.median(patch[sm], 0)
                else:
                    col = patch.reshape(-1, 3).mean(0)
                # shade toward the neighbouring live pixels: blend sclera colour with a TELEA inpaint of the hole
                base = w.copy(); base[si] = col
                tel = cv2.inpaint(base.clip(0, 255).astype(np.uint8), si.astype(np.uint8), 2, cv2.INPAINT_TELEA).astype(np.float32)
                w[si] = 0.3 * col + 0.7 * tel[si]
        if glint < 1.0:
            gl = find_glint(src, ob)
            if gl is not None:
                (gx, gy), gr = gl; d = np.asarray(targets[e]) - ob.c
                Xg, Yg = np.meshgrid(np.arange(xa, xb), np.arange(ya, yb))
                # remove the glint that rode along with the iris: replace by the iris pixels around it (blurred ring median)
                moved = np.array([gx, gy]) + d; rm = ((Xg - moved[0]) ** 2 + (Yg - moved[1]) ** 2) < (gr + 1) ** 2
                if rm.any():
                    ring = ((Xg - moved[0]) ** 2 + (Yg - moved[1]) ** 2 < (gr + 3) ** 2) & ~rm
                    w[rm] = np.median(w[ring], 0) if ring.any() else w[rm]
                # re-stamp the original glint pixels at g + glint*d
                tgt = np.array([gx, gy]) + glint * d; sh = tgt - np.array([gx, gy])
                gm = np.exp(-(((Xg - tgt[0]) ** 2 + (Yg - tgt[1]) ** 2) / (2 * (gr * 0.8) ** 2)))
                gsrc = cv2.remap(src, (Xg - sh[0]).astype(np.float32), (Yg - sh[1]).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                lift = (gsrc.mean(2) - w.mean(2)).clip(0)[..., None] / 255
                w = w + gm[..., None] * np.clip(lift * 3, 0, 1) * (gsrc - w)
                if stats is not None: st["glint"] = [round(float(gx), 1), round(float(gy), 1)]
        # feather: blend only where the field moved or filled
        mv = (np.abs(SX - np.arange(xa, xb)[None]) + np.abs(SY - np.arange(ya, yb)[:, None]) > 0.02) | inv
        mk = cv2.GaussianBlur(cv2.dilate(mv.astype(np.float32), np.ones((3, 3))), (0, 0), 1.2)[..., None]
        reg = out[ya:yb, xa:xb].astype(np.float32)
        out[ya:yb, xa:xb] = (mk * w + (1 - mk) * reg).clip(0, 255).astype(np.uint8)
    return out


class OneEuro:
    def __init__(s, fmin=1.0, beta=0.02, dcut=1.0, fps=19.4):
        s.fmin, s.beta, s.dcut, s.T = fmin, beta, dcut, 1 / fps; s.x = None; s.dx = 0

    def __call__(s, x):
        a = lambda fc: 1 / (1 + 1 / (2 * math.pi * fc * s.T))
        if s.x is None: s.x = np.array(x, float); return s.x
        dx = (x - s.x) / s.T; s.dx = a(s.dcut) * dx + (1 - a(s.dcut)) * s.dx
        fc = s.fmin + s.beta * np.linalg.norm(s.dx); s.x = a(fc) * x + (1 - a(fc)) * s.x
        return s.x

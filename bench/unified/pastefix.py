"""Pipeline-trace fixes #7/#8 (opt-in by env; nothing changes unless a flag is set).

PIPE_FIX=1          #8: proper rounding (rint) at every float->uint8 step, anti-aliased cubic normalise warp (pre-blur by the
                    local downscale factor, then INTER_CUBIC), cubic inverse warp at paste-back, single quantisation
                    (adapters hand the patch over as float, rounded once here), optional extra feather PASTE_FEATHER px.
PASTE_MODE=eyeonly  #7: paste back ONLY the pixels the edit changed inside the eye mask (iris + eyelid region): the per-pixel
                    change mask (|edit - src| >= PASTE_DIFF grey levels), dilated by PASTE_DILATE px and softened, times the
                    eye mask; it is mapped at native camera resolution and every pixel with alpha 0 stays BIT-IDENTICAL to
                    the input frame. Needs the model-input patch (src); without it falls back to the eye mask.
PASTE_FEATHER=px    extra Gaussian feather (sigma, frame px) on the pasted alpha (default 0 = the mask's own feather).
Default (no flags): core.paste_back runs the legacy code path untouched (bilinear, float->uint8 truncation).
Self-contained (numpy + cv2 only) so pipeline_trace / score_after / detect can all load the same copy.
"""
import os
import numpy as np, cv2


def flags():
    e = os.environ.get
    return dict(fix=e("PIPE_FIX", "0") == "1", mode=e("PASTE_MODE", "full").strip().lower(),
                feather=float(e("PASTE_FEATHER", "0") or 0), dil=int(e("PASTE_DILATE", "3") or 3), diff=float(e("PASTE_DIFF", "1") or 1))


def active():
    f = flags(); return f["fix"] or f["mode"] == "eyeonly"


def to_u8(x, fix=None):
    """float image -> uint8. PIPE_FIX: round to nearest (unbiased); legacy: truncation (mean bias -0.5 grey level)."""
    if fix is None: fix = flags()["fix"]
    return np.clip(np.rint(x), 0, 255).astype(np.uint8) if fix else np.clip(x, 0, 255).astype(np.uint8)


def _proj(Wi, x, y):
    v = Wi @ np.array([x, y, 1.]); return v[:2] / v[2]


def warp_in(full, W, size=(256, 64), fix=None):
    """Model-input normalise warp (frame -> patch). Legacy: bilinear. PIPE_FIX: blur the source ROI by the local downscale
    factor (anti-alias), then INTER_CUBIC with replicated border. Output uint8 like the legacy warp."""
    if fix is None: fix = flags()["fix"]
    if not fix: return cv2.warpPerspective(full, W, size)
    Wi = np.linalg.inv(W); cx, cy = size[0] / 2, size[1] / 2; c = _proj(Wi, cx, cy)
    s = max(np.linalg.norm(_proj(Wi, cx + 1, cy) - c), np.linalg.norm(_proj(Wi, cx, cy + 1) - c))   # frame px per patch px
    src, Wuse = full, W
    if s > 1.25:   # downscale: Gaussian anti-alias on the ROI only (cheap on 1080p)
        H, Wd = full.shape[:2]; cs = np.array([_proj(Wi, x, y) for x, y in ((0, 0), (size[0], 0), (0, size[1]), tuple(size))])
        pad = int(4 * s) + 4; x0, y0 = np.maximum(np.floor(cs.min(0)) - pad, 0).astype(int); x1, y1 = np.minimum(np.ceil(cs.max(0)) + pad, [Wd, H]).astype(int)
        if x1 > x0 and y1 > y0:
            src = cv2.GaussianBlur(full[y0:y1, x0:x1], (0, 0), 0.5 * float(np.sqrt(s * s - 1)))
            Wuse = W @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.]])
    out = cv2.warpPerspective(src.astype(np.float32), Wuse, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return to_u8(out, True)


def change_mask(patch, src, mask, dil=3, thr=1.0):
    """eye-only alpha in patch space: pixels the edit changed (>= thr grey levels), dilated + softened, times the eye mask."""
    d = (np.abs(np.asarray(patch, np.float32) - np.asarray(src, np.float32)).max(2) >= thr - 1e-3).astype(np.float32)
    if not d.any(): return np.zeros_like(mask, np.float32)
    d = cv2.dilate(d, np.ones((2 * dil + 1, 2 * dil + 1), np.uint8))
    d = np.clip(cv2.GaussianBlur(d, (0, 0), max(1., dil / 2.)), 0, 1)
    return (mask.astype(np.float32) * d).astype(np.float32)


def paste(img, patch, W, mask, src=None, fix=None, mode=None, feather=None):
    """Composite the edited patch back into the full frame (see module doc). Only the alpha>0 ROI is touched."""
    f = flags(); fix = f["fix"] if fix is None else fix; mode = f["mode"] if mode is None else mode
    feather = f["feather"] if feather is None else feather
    H, Wd = img.shape[:2]; Wi = np.linalg.inv(W)
    a_p = mask.astype(np.float32)
    if mode == "eyeonly" and src is not None: a_p = change_mask(patch, src, mask, f["dil"], f["diff"])
    a = cv2.warpPerspective(a_p, Wi, (Wd, H), flags=cv2.INTER_LINEAR)
    if feather > 0: a = cv2.GaussianBlur(a, (0, 0), feather)
    a[a < 1. / 512] = 0.
    ys, xs = np.nonzero(a)
    if len(ys) == 0: return img.copy()
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.]]) @ Wi
    p = cv2.warpPerspective(np.asarray(patch, np.float32), T, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC if fix else cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    roi = img[y0:y1, x0:x1]; ar = a[y0:y1, x0:x1, None]
    o = to_u8(roi.astype(np.float32) * (1 - ar) + p * ar, fix)
    out = img.copy(); out[y0:y1, x0:x1] = np.where(ar > 0, o, roi)
    return out

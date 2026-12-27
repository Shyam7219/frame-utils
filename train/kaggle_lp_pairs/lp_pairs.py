# EyeLock LP teacher pairs (PRIVATE kernel; personal use only). For each of Shyam's reading/dot frames:
# LivePortrait moves the eyeball keypoints (11, 15) + lid hold (kp13) until judge1 (ETH-XGaze) reads his REAL camera look
# (median of judge1 on the same session's camera frames), pastes only the eyes into the real crop, then keeps the pair only
# if judge2 (never optimised) also agrees. Output: FAZE 256x64 pairs  lp<ses>_jpg / _tjpg / _y / _ty  (+ sheet, stats).
import os, sys, json, time, glob, subprocess
import numpy as np, cv2
T0 = time.time(); OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/log.txt", "w")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
subprocess.run("pip install -q onnxruntime huggingface_hub", shell=True)
LP = "/kaggle/working/LivePortrait"
if not os.path.exists(LP): subprocess.run(f"git clone -q --depth 1 https://github.com/KwaiVGI/LivePortrait.git {LP}", shell=True, check=True)
from huggingface_hub import snapshot_download
snapshot_download("KwaiVGI/LivePortrait", local_dir=f"{LP}/pretrained_weights", allow_patterns=["liveportrait/*"])
sys.path.insert(0, LP)
import torch, onnxruntime as ort
from src.config.inference_config import InferenceConfig
from src.live_portrait_wrapper import LivePortraitWrapper
cfg = InferenceConfig(); cfg.flag_use_half_precision = False; W = LivePortraitWrapper(cfg); P("LP ready on", W.device, round(time.time() - T0), "s")

SRC = glob.glob("/kaggle/input/**/lp_src.npz", recursive=True)[0]; D = os.path.dirname(SRC)
z = np.load(SRC, allow_pickle=True); crops, M, Y, TY, CAM, SES = z["crop"], z["M"], z["y"], z["ty"], z["cam"], z["ses"]
J1 = ort.InferenceSession(f"{D}/eth_xgaze_resnet18.onnx", providers=["CPUExecutionProvider"])
J2 = ort.InferenceSession(f"{D}/resnet18_gaze.onnx", providers=["CPUExecutionProvider"])
CROP = int(round(224 / ((960 / 600) / (1400 / 680)))); NORM = lambda x: ((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)
def judge1(rgb):
    o = (512 - CROP) // 2; f = cv2.resize(rgb[o:o + CROP, o:o + CROP], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return np.degrees(J1.run(None, {"image": NORM(f)})[0][0])
def judge2(rgb):
    yl, pl = J2.run(None, {J2.get_inputs()[0].name: NORM(cv2.resize(rgb[96:416, 96:416], (448, 448)).astype(np.float32) / 255)})
    dec = lambda l: float((np.exp(l - l.max()) / np.exp(l - l.max()).sum() * np.arange(90)).sum() * 4 - 180)
    return np.array([dec(pl[0]), dec(yl[0])])
img = lambda i: cv2.cvtColor(cv2.imdecode(np.frombuffer(crops[i], np.uint8), 1), cv2.COLOR_BGR2RGB)

PAD, LID, EYE_KP, ITERS = 104, float(os.environ.get("LP_LID", "0.5")), [11, 15], 5
class Face:
    def __init__(s, rgb):
        s.big = cv2.copyMakeBorder(rgb, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT)
        x = W.prepare_source(s.big); s.f = W.extract_feature_3d(x); s.ki = W.get_kp_info(x); s.xs = W.transform_keypoint(s.ki)
    def render(s, dx, dy):
        k2 = dict(s.ki); e = s.ki["exp"].clone(); e[:, EYE_KP, 0] += dx; e[:, EYE_KP, 1] += dy; e[:, 13, 1] += LID * dy; k2["exp"] = e
        o = W.parse_output(W.warp_decode(s.f, s.xs, W.stitching(s.xs, W.transform_keypoint(k2)))["out"])[0]
        sc = o.shape[0] / s.big.shape[0]; a, b = int(round(PAD * sc)), int(round((PAD + 512) * sc))
        return cv2.resize(o[a:b, a:b], (512, 512), interpolation=cv2.INTER_CUBIC)
def paste(real, rec, edit):
    d = np.abs(edit.astype(np.float32) - rec.astype(np.float32)).max(2)
    m = cv2.GaussianBlur(cv2.dilate((d > 12).astype(np.float32), np.ones((25, 25))), (0, 0), 9); m[300:] = 0
    m = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
    e2 = np.clip(edit.astype(np.float32) + (real.reshape(-1, 3).mean(0) - rec.reshape(-1, 3).mean(0)), 0, 255)
    return (m * e2 + (1 - m) * real).astype(np.uint8)

# per-session real camera look, as each judge reads it
C1, C2 = {}, {}
for s in np.unique(SES):
    cam = [i for i in range(len(SES)) if SES[i] == s and CAM[i]]
    C1[s] = np.median([judge1(img(i)) for i in cam], 0); C2[s] = np.median([judge2(img(i)) for i in cam], 0)
    sp = np.median([np.linalg.norm(judge2(img(i)) - C2[s]) for i in cam])
    P(f"session {s}: camera frames {len(cam)} judge1 {C1[s].round(1)} judge2 {C2[s].round(1)} judge2 spread {sp:.1f}")

LIMIT = int(os.environ.get("LIMIT", "100000")); todo = [i for i in range(len(SES)) if not CAM[i]][:LIMIT]
pairs = {}; stats = []; sheet = []
for n, i in enumerate(todo):
    real = img(i); s = int(SES[i]); luma = float(cv2.cvtColor(real, cv2.COLOR_RGB2GRAY)[150:400, 120:392].mean())
    F = Face(real); rec = F.render(0, 0); g0 = judge1(rec) - C1[s]
    h = 0.01; J = np.stack([(judge1(F.render(h, 0)) - C1[s] - g0) / h, (judge1(F.render(0, -h)) - C1[s] - g0) / -h], 1)
    p = np.zeros(2); g = g0; best = (np.linalg.norm(g0), p.copy(), rec)
    for _ in range(ITERS):
        p2 = np.clip(p + np.clip(np.linalg.lstsq(J, -g, rcond=None)[0], -.03, .03), -.045, .045); im = F.render(*p2); g2 = judge1(im) - C1[s]
        dp = p2 - p
        if np.linalg.norm(dp) > 1e-6: J += np.outer((g2 - g) - J @ dp, dp) / (dp @ dp)
        p, g = p2, g2
        if np.linalg.norm(g) < best[0]: best = (np.linalg.norm(g), p.copy(), im)
        if np.linalg.norm(g) < 1.5: break
    pst = paste(real, rec, best[2])
    b2, a2 = float(np.linalg.norm(judge2(real) - C2[s])), float(np.linalg.norm(judge2(pst) - C2[s]))
    keep = a2 <= float(os.environ.get("KEEP_J2", "4.0")) and best[0] <= 4.0 and luma >= float(os.environ.get("LUMA_MIN", "50"))
    stats.append(dict(i=int(i), ses=s, luma=round(luma), label_deg=np.degrees(Y[i][:2]).round(1).tolist(), j1_after=round(float(best[0]), 1),
                      j2_before=round(b2, 1), j2_after=round(a2, 1), offset=best[1].round(4).tolist(), keep=bool(keep)))
    if keep:
        a = cv2.warpPerspective(real, M[i], (256, 64)); b = cv2.warpPerspective(pst, M[i], (256, 64)); k = f"lp{s}"
        L = pairs.setdefault(k, dict(jpg=[], tjpg=[], y=[], ty=[]))
        L["jpg"].append(cv2.imencode(".jpg", a[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        L["tjpg"].append(cv2.imencode(".jpg", b[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        L["y"].append(Y[i]); L["ty"].append(TY[i])
        if len(sheet) < 40 and n % 10 == 0: sheet.append(np.hstack([a, b]))
    if n % 50 == 0: P(n, "/", len(todo), "kept", sum(len(v["y"]) for v in pairs.values()), round(time.time() - T0), "s", stats[-1])
out = {}
for k, L in pairs.items():
    out[f"{k}_jpg"] = np.array(L["jpg"], dtype=object); out[f"{k}_tjpg"] = np.array(L["tjpg"], dtype=object)
    out[f"{k}_y"] = np.array(L["y"], np.float32); out[f"{k}_ty"] = np.array(L["ty"], np.float32)
np.savez(f"{OUT}/lp_pairs.npz", **out)
if sheet: cv2.imwrite(f"{OUT}/pairs_sheet.jpg", cv2.cvtColor(np.vstack(sheet), cv2.COLOR_RGB2BGR))
kept = [x for x in stats if x["keep"]]; med = lambda L, k: round(float(np.median([x[k] for x in L])), 1) if L else None
summ = dict(frames=len(stats), kept=len(kept), j2_before_all=med(stats, "j2_before"), j2_after_all=med(stats, "j2_after"),
            j2_before_kept=med(kept, "j2_before"), j2_after_kept=med(kept, "j2_after"), minutes=round((time.time() - T0) / 60, 1))
json.dump(dict(summary=summ, frames=stats), open(f"{OUT}/result.json", "w"), indent=1); P("SUMMARY", summ)

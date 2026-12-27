# LP teacher flicker test on 3 s of consecutive reading frames. Per frame: warm-start the eye offset from the previous
# frame, 2 solver steps toward Shyam's real camera-look gaze (judge1), EMA-smooth the offset and the paste mask over
# time, paste the eyes into the crop, then warp back into the original camera frame.
# Metrics: eye-region frame-to-frame change (output vs input) and judge2 gaze jitter (output vs input).
# Saves logs/lp_truth/video_side.mp4 (input | output, face area) + video.json.
import sys, os, json
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], "1"]
exec(open(f"{HERE}/lp_truth.py").read().split("KS = [")[0])     # W, Face, gaze, judge2, c1, c2, T, img, R, OUTD
V = np.load(f"{R}/logs/lp_truth/video.npz", allow_pickle=True)
dec = lambda b, flag=1: cv2.imdecode(np.frombuffer(b, np.uint8), flag)
A_P, A_M = 0.5, 0.5                       # EMA weights (new value) for offset and mask
p = np.zeros(2); J = None; mask_s = None; outs, ins, g_in, g_out, eye_in, eye_out = [], [], [], [], [], []
for n in range(len(V["frame"])):
    raw = dec(V["raw"][n]); crop = cv2.cvtColor(dec(V["crop"][n]), cv2.COLOR_BGR2RGB); Wm = V["W"][n]
    F = Face(crop); rec = F.render(0, 0); g0 = gaze(rec)
    if J is None:
        h = 0.01; J = np.stack([(gaze(F.render(h, 0)) - g0) / h, (gaze(F.render(0, -h)) - g0) / -h], 1)
    q = p.copy(); im = F.render(*q); g = gaze(im) - c1
    for _ in range(2):
        q2 = np.clip(q + np.clip(np.linalg.lstsq(J, -g, rcond=None)[0], -.02, .02), -.045, .045)
        im2 = F.render(*q2); g2 = gaze(im2) - c1; dq = q2 - q
        if np.linalg.norm(dq) > 1e-6: J += np.outer((g2 - g) - J @ dq, dq) / (dq @ dq)
        q, g, im = q2, g2, im2
    p = A_P * q + (1 - A_P) * p if n else q
    ed = F.render(*p)
    d = np.abs(ed.astype(np.float32) - rec.astype(np.float32)).max(2)
    m = cv2.GaussianBlur(cv2.dilate((d > 12).astype(np.float32), np.ones((25, 25))), (0, 0), 9); m[300:] = 0
    mask_s = m if mask_s is None else A_M * m + (1 - A_M) * mask_s
    mm = cv2.GaussianBlur(mask_s, (0, 0), 3)[..., None]
    e2 = np.clip(ed.astype(np.float32) + (crop.reshape(-1, 3).mean(0) - rec.reshape(-1, 3).mean(0)), 0, 255)
    pst = (mm * e2 + (1 - mm) * crop).astype(np.uint8)
    # back into the camera frame: only where the mask is on
    Hh, Ww = raw.shape[:2]; Wi = np.linalg.inv(Wm)
    back = cv2.warpPerspective(cv2.cvtColor(pst, cv2.COLOR_RGB2BGR), Wi, (Ww, Hh)); mb = cv2.warpPerspective(mm[..., 0], Wi, (Ww, Hh))[..., None]
    out = (mb * back + (1 - mb) * raw).astype(np.uint8)
    ins.append(raw); outs.append(out)
    g_in.append(judge2(crop)); g_out.append(judge2(pst)); eye_in.append(crop[150:300, 100:412].astype(np.float32)); eye_out.append(pst[150:300, 100:412].astype(np.float32))
    print(n, "offset", p.round(4), "j1 err", round(float(np.linalg.norm(gaze(pst) - c1)), 1), flush=True)

dif = lambda L: float(np.mean([np.abs(L[i] - L[i - 1]).mean() for i in range(1, len(L))]))
jit = lambda G: float(np.median([np.linalg.norm(G[i] - G[i - 1]) for i in range(1, len(G))]))
err = lambda G: float(np.median([np.linalg.norm(g - c2) for g in G]))
res = dict(eye_change_per_frame_in=round(dif(eye_in), 2), eye_change_per_frame_out=round(dif(eye_out), 2),
           judge2_jitter_in_deg=round(jit(g_in), 2), judge2_jitter_out_deg=round(jit(g_out), 2),
           judge2_err_vs_camera_in=round(err(g_in), 1), judge2_err_vs_camera_out=round(err(g_out), 1))
json.dump(res, open(f"{OUTD}/video.json", "w"), indent=1); print("RESULT", res)
# side-by-side video of the face area, slowed to 10 fps so flicker is easy to see
ys, xs = [], []
for n in range(len(outs)):
    c = np.linalg.inv(V["W"][n]) @ np.array([256, 230, 1.]); ys.append(c[1] / c[2]); xs.append(c[0] / c[2])
cy, cx = int(np.median(ys)), int(np.median(xs)); s = 170
vw = cv2.VideoWriter(f"{OUTD}/video_side.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (4 * s, 2 * s))
for a, b in zip(ins, outs):
    cut = lambda im: cv2.resize(im[max(cy - s, 0):cy + s, max(cx - s, 0):cx + s], (2 * s, 2 * s))
    vw.write(np.hstack([cut(a), cut(b)]))
vw.release()
cv2.imwrite(f"{OUTD}/video_strip.jpg", np.vstack([np.hstack([cv2.resize(ins[n][cy - 60:cy + 40, cx - 150:cx + 150], (450, 150)),
                                                       cv2.resize(outs[n][cy - 60:cy + 40, cx - 150:cx + 150], (450, 150))]) for n in range(0, len(outs), 6)]))

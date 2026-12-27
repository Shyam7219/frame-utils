#!/usr/bin/env python3
"""Personal gaze data recorder (Mac + Windows).

A dot moves around a full-screen window; follow it with your eyes. Each saved frame gets the dot's screen
position, so training knows exactly where you were looking. Also records 'look at the camera' frames.
Keys: SPACE = start / pause, ESC = quit. About 10 minutes for a full session.

  python record_dots.py --camera 0 --out ../data_raw/mydots_mac --screen-w-cm 30.4 --screen-h-cm 19.7 --camera-above-cm 1.0

Round 11 options (all optional; the defaults behave exactly like the old recorder and the output format is unchanged:
frames/NNNNNN.jpg + labels.json with screen_px, screen_cm, camera_above_cm, samples[file, t, camera, dot_px]):
  --cam-every N          a 'look at the camera' target before every N-th dot (old: 8). 3 = a camera look close in time to every dot.
  --bg gray|white|black  window colour. gray/white light your face from the screen (old: black).
  --coverage full        dots reach the screen edges and corners (9x6 grid, 2-98 %), not only the 5-95 % middle.
  --head-moves K         every K dots: a short cue ('turn head a little LEFT' ...), then a camera look at the new head pose.
  --hud on|off           live quality check (face size, eye brightness, blinks) on the start/pause screen and a small line while recording.
  --drop-blinks          do not save frames taken during a blink.
  --fake DIR|synthetic   test mode without the camera: frames come from an image folder (or a synthetic gray frame).
Extra per-sample keys (q = quality, head_cue) and top-level keys (recorder settings) are only added, never renamed.
"""
import argparse, json, os, random, threading, time, platform, glob
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
LANDMARKER = os.environ.get("EYELOCK_LANDMARKER", os.path.join(ROOT, "benchdata", "face_landmarker.task"))
COLORS = {  # bg, text, dot, camera dot
    "black": ("black", "white", "red", "lime"),
    "gray": ("#c8c8c8", "black", "#d00000", "#007a00"),
    "white": ("white", "black", "#d00000", "#007a00")}
CUES = ["straight", "a little LEFT", "a little RIGHT", "a little UP", "a little DOWN", "tilt LEFT", "tilt RIGHT"]
# quality thresholds (1280x720 frame)
FACE_MIN, FACE_GOOD = 300, 380      # face width px (cheek to cheek). 380 px ~ eye 70+ px wide
EYE_DARK, EYE_BRIGHT = 70, 225      # mean luma of the eye region
BLINK_RATIO, BLINK_ABS = 0.6, 0.12  # EAR below 0.6 x your open-eye median (or below 0.12) = blink


# ------------------------------------------------------------------ targets
def make_targets(points=60, cam_every=8, coverage="std", head_moves=0, seed=None):
    """List of (u, v) in 0..1, ('cam', 'cam') camera looks and ('cue', name) head cues.
    Defaults reproduce the old recorder exactly (same grid, same random range, camera look inserted every 8)."""
    rng = random.Random(seed) if seed is not None else random
    if coverage == "full":
        grid = [(x, y) for y in np.linspace(.03, .97, 6) for x in np.linspace(.02, .98, 9)]
        lo_x, hi_x, lo_y, hi_y = .02, .98, .03, .97
    else:
        grid = [(x, y) for y in np.linspace(.06, .94, 5) for x in np.linspace(.05, .95, 7)]
        lo_x, hi_x, lo_y, hi_y = .04, .96, .05, .95
    rnd = [(rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)) for _ in range(max(0, points - len(grid)))]
    targets = grid + rnd; rng.shuffle(targets)
    if cam_every > 0:
        for k in range(0, len(targets), cam_every): targets.insert(k, ("cam", "cam"))   # same expression as the old code
    if head_moves > 0:   # cue -> camera look at the new head pose -> dots
        out, nd, ci = [], 0, 0
        for t in targets:
            if t[0] not in ("cam", "cue"):
                if nd % head_moves == 0:
                    if out and out[-1][0] == "cam": out.pop()   # the cue brings its own camera look
                    out += [("cue", CUES[ci % len(CUES)]), ("cam", "cam")]; ci += 1
                nd += 1
            out.append(t)
        targets = out
    return targets


# ------------------------------------------------------------------ quality
L_EYE, R_EYE = [33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]   # MediaPipe 6-point eye contours (EAR)


def ear(p, idx):
    a, b, c, d, e, f = (p[i] for i in idx)
    return (np.linalg.norm(b - f) + np.linalg.norm(c - e)) / (2 * np.linalg.norm(a - d) + 1e-6)


def frame_quality(frame_bgr, lmk_detect):
    """Face width, eye width, eye-region brightness, EAR for one frame. lmk_detect(rgb_small) -> list of (x, y) in 0..1 or None."""
    H, W = frame_bgr.shape[:2]; s = 640 / W
    small = cv2.resize(frame_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY); frame_luma = float(gray.mean())
    pts = lmk_detect(np.ascontiguousarray(small[:, :, ::-1]))
    if pts is None: return dict(face=False, frame_luma=round(frame_luma, 1))
    p = np.array(pts, np.float32) * [W, H]
    face_px = float(np.linalg.norm(p[234] - p[454])); eye_px = float((np.linalg.norm(p[33] - p[133]) + np.linalg.norm(p[362] - p[263])) / 2)
    lum = []
    for idx in (L_EYE, R_EYE):   # eye + socket: box around the eye contour, padded by 40 % of the eye width
        q = p[idx]; x0, y0 = q.min(0); x1, y1 = q.max(0); pad = .4 * (x1 - x0)
        x0, x1 = int(max(0, x0 - pad)), int(min(W, x1 + pad)); y0, y1 = int(max(0, y0 - pad)), int(min(H, y1 + pad))
        if x1 > x0 and y1 > y0: lum.append(gray[y0:y1, x0:x1].mean())
    e = (ear(p, L_EYE) + ear(p, R_EYE)) / 2
    return dict(face=True, face_px=round(face_px), eye_px=round(eye_px), eye_luma=round(float(np.mean(lum)), 1) if lum else None,
                frame_luma=round(frame_luma, 1), ear=round(float(e), 3))


class BlinkTracker:
    def __init__(s): s.open = []
    def __call__(s, e):
        med = float(np.median(s.open)) if len(s.open) >= 15 else 0.28
        blink = e < BLINK_ABS or e < BLINK_RATIO * med
        if not blink: s.open = (s.open + [e])[-150:]
        return blink


def advice(q):
    """(level, text): level 0 = good, 1 = so-so, 2 = bad."""
    if not q or not q.get("face"): return 2, "NO FACE - sit in front of the camera"
    msgs, lvl = [], 0
    if q["face_px"] < FACE_MIN: msgs.append(f"face {q['face_px']} px: MOVE CLOSER"); lvl = 2
    elif q["face_px"] < FACE_GOOD: msgs.append(f"face {q['face_px']} px: a bit closer"); lvl = max(lvl, 1)
    el = q.get("eye_luma")
    if el is not None and el < EYE_DARK: msgs.append(f"eyes dark ({el:.0f}): add a FRONT light"); lvl = 2
    elif el is not None and el > EYE_BRIGHT: msgs.append(f"eyes too bright ({el:.0f})"); lvl = max(lvl, 1)
    if el is not None and q["frame_luma"] - el > 30: msgs.append("backlit: close the curtain behind you"); lvl = max(lvl, 1)
    if q.get("blink"): msgs.append("blink"); lvl = max(lvl, 1)
    base = f"face {q['face_px']}px  eye {q['eye_px']}px  eye light {el}  EAR {q['ear']}"
    return lvl, base + ("  |  " + "; ".join(msgs) if msgs else "  |  OK")


def make_detector():
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1))
    def detect(rgb):
        r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return [(q.x, q.y) for q in r.face_landmarks[0]] if r.face_landmarks else None
    return detect


# ------------------------------------------------------------------ frame sources
class FakeCam:
    """Camera stand-in for tests: cycles through an image folder, or a synthetic gray frame."""
    def __init__(s, src):
        s.files = [] if src == "synthetic" else sorted(glob.glob(os.path.join(src, "*.jpg")) + glob.glob(os.path.join(src, "*.png")))
        s.i = 0
    def read(s):
        time.sleep(1 / 30)
        if not s.files: return True, np.full((720, 1280, 3), 128, np.uint8)
        f = cv2.imread(s.files[s.i % len(s.files)]); s.i += 1
        return f is not None, f
    def release(s): pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--screen-w-cm", type=float, required=True, help="visible screen width in cm")
    ap.add_argument("--screen-h-cm", type=float, required=True, help="visible screen height in cm")
    ap.add_argument("--camera-above-cm", type=float, default=1.0, help="camera lens distance above the top screen edge")
    ap.add_argument("--points", type=int, default=60); ap.add_argument("--hold", type=float, default=2.2, help="seconds per dot")
    ap.add_argument("--settle", type=float, default=0.7, help="seconds skipped after each dot jump (eyes still moving)")
    ap.add_argument("--cam-every", type=int, default=8, help="camera-look target before every N-th dot (0 = none)")
    ap.add_argument("--bg", choices=list(COLORS), default="black", help="gray/white light the face from the screen")
    ap.add_argument("--coverage", choices=["std", "full"], default="std", help="full = dots reach edges and corners")
    ap.add_argument("--head-moves", type=int, default=0, help="every K dots: head-pose cue, then a camera look (0 = off)")
    ap.add_argument("--cue-secs", type=float, default=3.0, help="seconds for each head cue (nothing saved)")
    ap.add_argument("--hud", choices=["on", "off"], default="on", help="live quality check")
    ap.add_argument("--drop-blinks", action="store_true", help="do not save frames taken during a blink")
    ap.add_argument("--fake", default=None, help="TEST: image folder or 'synthetic' instead of the camera")
    ap.add_argument("--windowed", default=None, help="TEST: e.g. 960x540 instead of full screen")
    ap.add_argument("--auto-start", action="store_true", help="TEST: start recording without SPACE")
    ap.add_argument("--max-seconds", type=float, default=0, help="TEST: save and quit after this many seconds")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)
    import tkinter as tk
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)

    if a.fake: cap = FakeCam(a.fake)
    else:
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_AVFOUNDATION
        cap = cv2.VideoCapture(a.camera, backend)
        if platform.system() == "Windows": cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
    latest = {"f": None, "q": None, "qt": 0.}; stop = threading.Event()
    def grab():
        while not stop.is_set():
            ok, f = cap.read()
            if ok: latest["f"] = f
    threading.Thread(target=grab, daemon=True).start()
    if a.hud == "on":
        detect = make_detector(); blink = BlinkTracker()
        def analyse():   # ~10 Hz on a 640-px copy, off the UI thread
            while not stop.is_set():
                f = latest["f"]
                if f is None: time.sleep(.05); continue
                q = frame_quality(f, detect)
                if q.get("face"): q["blink"] = bool(blink(q["ear"]))
                latest["q"], latest["qt"] = q, time.time(); time.sleep(.05)
        threading.Thread(target=analyse, daemon=True).start()

    BG, FG, DOT, CAMDOT = COLORS[a.bg]
    root = tk.Tk(); root.configure(bg=BG)
    if a.windowed:
        W, H = map(int, a.windowed.split("x")); root.geometry(f"{W}x{H}+40+40")
    else:
        root.attributes("-fullscreen", True); W, H = root.winfo_screenwidth(), root.winfo_screenheight()
    cv_ = tk.Canvas(root, width=W, height=H, bg=BG, highlightthickness=0); cv_.pack()
    intro = ("Follow the dot with your EYES (keep head natural).\nA green dot at the top = look at the CAMERA."
             + ("\nWhen words appear, move your HEAD as asked and hold it there." if a.head_moves else "")
             + "\nBlink only when the dot jumps.\nSPACE to start, ESC to quit.")
    msg = cv_.create_text(W // 2, H // 2, fill=FG, font=("Helvetica", 22), text=intro)
    hud_big = cv_.create_text(W // 2, H // 2 + 150, fill=FG, font=("Helvetica", 18), text="")
    hud = cv_.create_text(12, H - 14, anchor="w", fill=FG, font=("Helvetica", 12), text="")
    dot = cv_.create_oval(0, 0, 0, 0, fill=DOT, outline="")
    targets = make_targets(a.points, a.cam_every, a.coverage, a.head_moves, a.seed)
    state = {"i": -1, "t0": 0., "run": False, "n": 0, "dropped": 0, "cue": "straight" if a.head_moves else None, "start": time.time()}
    meta = {"screen_px": [W, H], "screen_cm": [a.screen_w_cm, a.screen_h_cm], "camera_above_cm": a.camera_above_cm, "samples": [],
            "recorder": dict(version=2, bg=a.bg, cam_every=a.cam_every, coverage=a.coverage, head_moves=a.head_moves, hold=a.hold,
                             settle=a.settle, fake=bool(a.fake), windowed=a.windowed)}

    def save():
        json.dump(meta, open(os.path.join(a.out, "labels.json"), "w"), indent=1)

    def show(t):
        if t[0] == "cue":
            cv_.coords(dot, 0, 0, 0, 0); cv_.itemconfig(msg, text=f"Move your HEAD {t[1]} and keep it there"
                                                         if t[1] != "straight" else "Head back to STRAIGHT and keep it there")
            state["cue"] = t[1]; return None
        cv_.itemconfig(msg, text="")
        if t[0] == "cam": x, y, col = W // 2, 6, CAMDOT
        else: x, y, col = int(t[0] * W), int(t[1] * H), DOT
        cv_.coords(dot, x - 12, y - 12, x + 12, y + 12); cv_.itemconfig(dot, fill=col)
        return x, y

    def hud_update():
        if a.hud != "on": return
        q = latest["q"] if time.time() - latest["qt"] < 1 else None
        lvl, txt = advice(q)
        col = {0: "#00a000", 1: "#c08000", 2: "#e00000"}[lvl]
        cv_.itemconfig(hud, text=txt if (not state["run"] or lvl) else "", fill=col)   # while recording: only show problems
        cv_.itemconfig(hud_big, text="" if state["run"] else ("Quality: " + txt), fill=col)

    def tick():
        hud_update()
        if a.max_seconds and time.time() - state["start"] > a.max_seconds: return quit_()
        if state["run"]:
            now = time.time(); t = targets[state["i"]] if 0 <= state["i"] < len(targets) else None
            dur = a.cue_secs if t and t[0] == "cue" else a.hold
            if state["i"] < 0 or now - state["t0"] > dur:
                state["i"] += 1; state["t0"] = now
                if state["i"] >= len(targets): return finish()
                state["xy"] = show(targets[state["i"]])
            elif t[0] != "cue" and now - state["t0"] > a.settle and latest["f"] is not None:  # skip the settle time (eyes still moving)
                q = latest["q"] if a.hud == "on" and now - latest["qt"] < .3 else None
                if a.drop_blinks and q and q.get("blink"): state["dropped"] += 1
                else:
                    f = latest["f"]; fn = f"{state['n']:06d}.jpg"
                    cv2.imwrite(os.path.join(a.out, "frames", fn), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    s = dict(file=fn, t=now, camera=t[0] == "cam", dot_px=list(state["xy"]))
                    if q: s["q"] = q
                    if state["cue"]: s["head_cue"] = state["cue"]
                    meta["samples"].append(s); state["n"] += 1
        root.after(66, tick)

    def finish():
        stop.set(); meta["dropped_blinks"] = state["dropped"]; save()
        cv_.itemconfig(msg, text=f"Done! {state['n']} frames saved.\nPress ESC."); cv_.coords(dot, 0, 0, 0, 0); state["run"] = False
        if a.max_seconds: root.after(500, root.destroy)

    def quit_():
        if meta["samples"]: meta["dropped_blinks"] = state["dropped"]; save()
        stop.set(); root.destroy()

    def key(e):
        if e.keysym == "space":
            state["run"] = not state["run"]; cv_.itemconfig(msg, text="" if state["run"] else "Paused - SPACE to continue")
        elif e.keysym == "Escape": quit_()
    root.bind("<Key>", key)
    if a.auto_start: state["run"] = True; cv_.itemconfig(msg, text="")
    root.after(100, tick); root.mainloop()
    cap.release()
    return meta


if __name__ == "__main__":
    main()

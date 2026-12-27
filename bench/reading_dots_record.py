"""Reading-size dot test: like reading, but we KNOW where the eyes are every frame (ground truth for tuning the iris-lock).
  camera 5 s -> dot hops word-by-word along 5 text lines (2x) -> camera 4 s between and after (drift check).
White screen + small black dot (face well lit). Saves raw.mp4, segments.json and per-frame dot position (targets.json). Esc aborts.
usage: python bench/reading_dots_record.py [out_dir]"""
import sys, os, time, json, cv2, numpy as np
out = sys.argv[1] if len(sys.argv) > 1 else "logs/reading_dots"; os.makedirs(out, exist_ok=True)
try:
    import tkinter as tk; _r = tk.Tk(); SW, SH = _r.winfo_screenwidth(), _r.winfo_screenheight(); _r.destroy()
except Exception: SW, SH = 1440, 900
HOP, LINES, WORDS = 0.4, 5, 8   # 0.4 s per word, 5 lines of 8 "words" (same area as the reading-test paragraph)
POS = [(int(80 + (SW - 260) * w / (WORDS - 1)), 140 + l * 62) for l in range(LINES) for w in range(WORDS)]
cap = cv2.VideoCapture(int(os.environ.get("CAM", "1")), cv2.CAP_AVFOUNDATION); cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
WIN = "EyeLock reading-dot test"; cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def camera_screen(msg, sub):
    im = np.full((SH, SW, 3), 255, np.uint8); cv2.arrowedLine(im, (SW // 2, SH // 2), (SW // 2, 60), (0, 0, 0), 22, tipLength=.2); cv2.circle(im, (SW // 2, 30), 22, (0, 0, 0), -1)
    cv2.putText(im, msg, (60, SH // 2 + 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3); cv2.putText(im, sub, (60, SH // 2 + 160), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    return im


def dot_screen(p, sub):
    im = np.full((SH, SW, 3), 255, np.uint8)
    for q in POS: cv2.circle(im, q, 3, (215, 215, 215), -1)   # faint "words" so it feels like a text block
    cv2.circle(im, p, 11, (0, 0, 0), -1); cv2.putText(im, sub, (80, SH - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 120), 2); return im


frames, seg, tgt = [], {}, []
def run(name, secs, scr, record=True, target=None):
    t0 = time.time(); seg[name] = [len(frames), None]
    while time.time() - t0 < secs:
        t = time.time() - t0; ok, fr = cap.read()
        if ok and record: frames.append(fr); tgt.append([name] + list(target(t) if target else (None, None)))
        cv2.imshow(WIN, scr(t, int(secs - t) + 1))
        if cv2.waitKey(1) == 27: sys.exit("aborted")
    seg[name][1] = len(frames)
def hop(t): return POS[min(int(t / HOP), len(POS) - 1)]
DUR = HOP * len(POS)
run("countdown", 5, lambda t, s: camera_screen("Sit a little CLOSER to the camera. First look INTO THE CAMERA", f"starting in {s}"), record=False)
run("camera", 5, lambda t, s: camera_screen("Look INTO THE CAMERA now", f"{s}"))
run("ready1", 2, lambda t, s: dot_screen(POS[0], "Now follow the black dot with your eyes (head still)"), record=False)
run("dots1", DUR, lambda t, s: dot_screen(hop(t), f"follow the dot - {s} s"), target=hop)
run("camera2", 4, lambda t, s: camera_screen("Look INTO THE CAMERA again", f"{s}"))
run("ready2", 2, lambda t, s: dot_screen(POS[0], "Once more: follow the dot"), record=False)
run("dots2", DUR, lambda t, s: dot_screen(hop(t), f"follow the dot - {s} s"), target=hop)
run("camera3", 4, lambda t, s: camera_screen("Last time: look INTO THE CAMERA", f"{s}"))
cap.release(); cv2.destroyAllWindows(); cv2.waitKey(1)
h, w = frames[0].shape[:2]; rec_s = 5 + DUR * 2 + 8; fps = len(frames) / rec_s
vw = cv2.VideoWriter(f"{out}/raw.mp4", cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
if not vw.isOpened(): vw = cv2.VideoWriter(f"{out}/raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
for f in frames: vw.write(f)
vw.release(); json.dump(dict(seg=seg, fps=fps, n=len(frames), screen=[SW, SH], hop=HOP, pos=POS), open(f"{out}/segments.json", "w")); json.dump(tgt, open(f"{out}/targets.json", "w"))
print(f"recorded {len(frames)} frames ({fps:.1f} fps) -> {out}/raw.mp4  segments {seg}")

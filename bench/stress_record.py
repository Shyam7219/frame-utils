"""Stress test recording: every situation a real call has, each as its own labelled segment (white screen, big black text).
  camera (calibration) -> read, head still -> read + slow head turns -> read + nods -> fast head shakes -> lean in/out
  -> blinks -> look far away (off screen) -> camera again.
A small black dot moves for the head-motion parts so the eyes keep looking at the screen while the head moves.
Saves raw.mp4 + segments.json (same format as the reading test). Esc aborts.
usage: python bench/stress_record.py [out_dir]"""
import sys, os, time, json, cv2, numpy as np
out = sys.argv[1] if len(sys.argv) > 1 else "logs/stress_test"; os.makedirs(out, exist_ok=True)
try:
    import tkinter as tk; _r = tk.Tk(); SW, SH = _r.winfo_screenwidth(), _r.winfo_screenheight(); _r.destroy()
except Exception: SW, SH = 1440, 900
TEXT = ("When we read on a screen during a video call our eyes jump from word to word and sweep back to the start of the next line. "
        "A good eye contact tool keeps the eyes calm and pointed at the camera while we keep reading, without blur, without colour "
        "change and without shaking. Keep reading these lines at your normal speed while you follow the instruction at the bottom.")
cap = cv2.VideoCapture(int(os.environ.get("CAM", "1")), cv2.CAP_AVFOUNDATION); cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
WIN = "EyeLock stress test"; cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def camera_screen(msg, sub):
    im = np.full((SH, SW, 3), 255, np.uint8); cv2.arrowedLine(im, (SW // 2, SH // 2), (SW // 2, 60), (0, 0, 0), 22, tipLength=.2); cv2.circle(im, (SW // 2, 30), 22, (0, 0, 0), -1)
    cv2.putText(im, msg, (60, SH // 2 + 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3); cv2.putText(im, sub, (60, SH // 2 + 160), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    return im


def text_screen(instr, sub):
    im = np.full((SH, SW, 3), 255, np.uint8); lines, cur = [], ""
    for wd in TEXT.split():
        if cv2.getTextSize(cur + " " + wd, cv2.FONT_HERSHEY_SIMPLEX, 1.25, 2)[0][0] > SW - 160: lines.append(cur); cur = wd
        else: cur = (cur + " " + wd).strip()
    lines.append(cur)
    for k, l in enumerate(lines): cv2.putText(im, l, (80, 140 + k * 62), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 2)
    cv2.rectangle(im, (0, SH - 170), (SW, SH), (235, 235, 235), -1)
    cv2.putText(im, instr, (80, SH - 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3); cv2.putText(im, sub, (80, SH - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 90, 90), 2)
    return im


def big(msg, sub):
    im = np.full((SH, SW, 3), 255, np.uint8); cv2.putText(im, msg, (80, SH // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3)
    cv2.putText(im, sub, (80, SH // 2 + 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (90, 90, 90), 2); return im


frames, seg = [], {}
def run(name, secs, scr, record=True):
    t0 = time.time(); seg[name] = [len(frames), None]
    while time.time() - t0 < secs:
        ok, fr = cap.read()
        if ok and record: frames.append(fr)
        cv2.imshow(WIN, scr(int(secs - (time.time() - t0)) + 1))
        if cv2.waitKey(1) == 27: sys.exit("aborted")
    seg[name][1] = len(frames)
PLAN = [("countdown", 5, lambda s: camera_screen("Get ready: first look INTO THE CAMERA", f"starting in {s}"), False),
        ("camera", 5, lambda s: camera_screen("Look INTO THE CAMERA now (head still)", f"{s}"), True),
        ("read_still", 10, lambda s: text_screen("READ the text. Keep your head STILL.", f"{s} s"), True),
        ("read_turns", 10, lambda s: text_screen("Keep reading + SLOWLY turn your head left and right", f"{s} s"), True),
        ("read_nods", 8, lambda s: text_screen("Keep reading + SLOWLY nod your head up and down", f"{s} s"), True),
        ("fast_shake", 6, lambda s: text_screen("Look at the text + shake your head FAST (left-right, up-down)", f"{s} s"), True),
        ("lean", 8, lambda s: text_screen("Keep reading + lean CLOSER to the screen, then BACK", f"{s} s"), True),
        ("blinks", 6, lambda s: big("BLINK several times (normal + slow blinks)", f"{s} s"), True),
        ("look_away", 6, lambda s: big("Look AWAY from the screen (left, right, down at desk)", f"{s} s"), True),
        ("camera_end", 4, lambda s: camera_screen("Look INTO THE CAMERA again", f"{s}"), True)]
for name, secs, scr, rec in PLAN: run(name, secs, scr, rec)
cap.release(); cv2.destroyAllWindows(); cv2.waitKey(1)
h, w = frames[0].shape[:2]; fps = len(frames) / sum(p[1] for p in PLAN if p[3])
vw = cv2.VideoWriter(f"{out}/raw.mp4", cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
if not vw.isOpened(): vw = cv2.VideoWriter(f"{out}/raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
for f in frames: vw.write(f)
vw.release(); json.dump(dict(seg=seg, fps=fps, n=len(frames)), open(f"{out}/segments.json", "w"))
print(f"recorded {len(frames)} frames ({fps:.1f} fps) -> {out}/raw.mp4  segments {seg}")

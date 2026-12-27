"""Reading test recording: (1) 4 s look at the CAMERA (calibration = true 'eye contact' iris spot), (2) 25 s read a paragraph
on screen. Saves the raw camera video + segment times. Camera is on only while the window is shown. Esc aborts.
usage: python bench/reading_record.py [out_dir]"""
import sys, os, time, json, cv2, numpy as np
out = sys.argv[1] if len(sys.argv) > 1 else "logs/reading_test"; os.makedirs(out, exist_ok=True)
try:
    import tkinter as tk; _r = tk.Tk(); SW, SH = _r.winfo_screenwidth(), _r.winfo_screenheight(); _r.destroy()
except Exception: SW, SH = 1440, 900
TEXT = ("When we read on a screen during a video call, our eyes jump in small steps from word to word and then sweep back to "
        "the start of the next line. People watching us notice these tiny movements at once, and the call starts to feel like we "
        "are reading a script instead of talking to them. A good eye contact tool must keep the eyes calm and pointed at the "
        "camera while the reader keeps reading. It should not blur the eyes, change their colour or remove the small white light "
        "reflection that makes eyes look alive. Keep reading these lines at your normal speed, the same way you would read your "
        "notes in an interview, and do not try to look at the camera now. Just read naturally until the timer reaches zero.")
cap = cv2.VideoCapture(int(os.environ.get("CAM", "1")), cv2.CAP_AVFOUNDATION); cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cv2.namedWindow("EyeLock reading test", cv2.WINDOW_NORMAL); cv2.setWindowProperty("EyeLock reading test", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
def camera_screen(msg, sub):
    im = np.full((SH, SW, 3), 255, np.uint8); cv2.arrowedLine(im, (SW // 2, SH // 2), (SW // 2, 60), (0, 0, 0), 22, tipLength=.2); cv2.circle(im, (SW // 2, 30), 22, (0, 0, 0), -1)   # white screen lights the face
    cv2.putText(im, msg, (60, SH // 2 + 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3); cv2.putText(im, sub, (60, SH // 2 + 160), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)
    return im
def text_screen(sub):
    im = np.full((SH, SW, 3), 255, np.uint8); words = TEXT.split(); lines, cur = [], ""
    for wd in words:
        if cv2.getTextSize(cur + " " + wd, cv2.FONT_HERSHEY_SIMPLEX, 1.25, 2)[0][0] > SW - 160: lines.append(cur); cur = wd
        else: cur = (cur + " " + wd).strip()
    lines.append(cur)
    for k, l in enumerate(lines): cv2.putText(im, l, (80, 140 + k * 62), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 2)
    cv2.putText(im, sub, (80, SH - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 120), 2); return im
frames, seg = [], {}
def run(name, secs, scr, record=True):
    t0 = time.time(); seg[name] = [len(frames), None]
    while time.time() - t0 < secs:
        ok, fr = cap.read()
        if ok and record: frames.append(fr)
        cv2.imshow("EyeLock reading test", scr(int(secs - (time.time() - t0)) + 1))
        if cv2.waitKey(1) == 27: sys.exit("aborted")
    seg[name][1] = len(frames)
run("countdown", 4, lambda s: camera_screen("Get ready: first look INTO THE CAMERA (top of screen)", f"starting in {s}"), record=False)
run("camera", 4, lambda s: camera_screen("Look INTO THE CAMERA now", f"{s}"))
run("reading", 25, lambda s: text_screen(f"Read the text normally - {s} s left"))
cap.release(); cv2.destroyAllWindows(); cv2.waitKey(1)
h, w = frames[0].shape[:2]; fps = len(frames) / 29
vw = cv2.VideoWriter(f"{out}/raw.mp4", cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
if not vw.isOpened(): vw = cv2.VideoWriter(f"{out}/raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
for f in frames: vw.write(f)
vw.release(); json.dump(dict(seg=seg, fps=fps, n=len(frames)), open(f"{out}/segments.json", "w"))
print(f"recorded {len(frames)} frames ({fps:.1f} fps) -> {out}/raw.mp4  segments {seg}")

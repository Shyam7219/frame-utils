"""Live test with a guide dot: full-screen window shows a big green dot that moves; the person just follows it.
Records the raw camera while the dot moves (smooth), then runs the current model on the frames afterwards and saves
a side-by-side video (left real, right EyeLock) + labelled stills. Camera is on only while the dot is shown.
usage: python bench/live_record.py [out_dir]   (Esc aborts)"""
import sys, os, time, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out = sys.argv[1] if len(sys.argv) > 1 else "logs/live_test"; os.makedirs(out, exist_ok=True)
try:
    import tkinter as tk; _r = tk.Tk(); SW, SH = _r.winfo_screenwidth(), _r.winfo_screenheight(); _r.destroy()
except Exception: SW, SH = 1440, 900
# (seconds, x, y, text): x/y in 0..1 of the screen; None = no dot (look away task)
PLAN = [(4, .5, .5, "Look at the green dot"), (3, .08, .08, "Top-left"), (3, .92, .08, "Top-right"),
        (3, .08, .92, "Bottom-left"), (3, .92, .92, "Bottom-right"), (3, None, None, "Look DOWN at your keyboard"),
        (3, .5, .5, "Back to the dot"), (5, .5, .5, "Keep looking at the dot - slowly turn your head left and right")]
cap = cv2.VideoCapture(int(os.environ.get("CAM", "1")), cv2.CAP_AVFOUNDATION); cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)   # CAM 0 = OBS Virtual Camera on this Mac, 1 = FaceTime HD
cv2.namedWindow("EyeLock test", cv2.WINDOW_NORMAL); cv2.setWindowProperty("EyeLock test", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
def screen(x, y, text, sub=""):
    im = np.zeros((SH, SW, 3), np.uint8)
    if x is not None: c = (int(x * SW), int(y * SH)); cv2.circle(im, c, 45, (0, 220, 0), -1); cv2.circle(im, c, 8, (255, 255, 255), -1)
    else: cv2.arrowedLine(im, (SW // 2, SH // 2 - 120), (SW // 2, SH - 80), (0, 220, 0), 18, tipLength=.25)
    cv2.putText(im, text, (40, SH // 2 if x is not None and abs(y - .5) > .2 else 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    if sub: cv2.putText(im, sub, (40, SH // 2 + 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (180, 180, 180), 2)
    return im
t0 = time.time()   # countdown (camera warming up meanwhile)
while time.time() - t0 < 5:
    cap.read(); cv2.imshow("EyeLock test", screen(.5, .5, f"Get ready - follow the green dot. Starting in {5 - int(time.time() - t0)}"))
    if cv2.waitKey(1) == 27: sys.exit("aborted")
frames = []; t0 = time.time(); seg_start = 0
for k, (dur, x, y, text) in enumerate(PLAN):
    while time.time() - t0 < seg_start + dur:
        ok, fr = cap.read()
        if ok: frames.append((time.time() - t0, k, fr))
        cv2.imshow("EyeLock test", screen(x, y, text, f"{seg_start + dur - (time.time() - t0):.0f}"))
        if cv2.waitKey(1) == 27: sys.exit("aborted")
    seg_start += dur
cap.release(); cv2.imshow("EyeLock test", screen(.5, .5, "Done - thank you! Processing...")); cv2.waitKey(800); cv2.destroyAllWindows(); cv2.waitKey(1)
print(f"recorded {len(frames)} frames in {seg_start}s ({len(frames) / seg_start:.1f} fps); running the model...", flush=True)
import eyelock_ours as E
pipe = E.Pipeline(); res = [(t, k, fr, pipe.process(fr)) for t, k, fr in frames]
h, w = frames[0][2].shape[:2]
vw = cv2.VideoWriter(f"{out}/side_by_side.mp4", cv2.VideoWriter_fourcc(*"mp4v"), len(frames) / seg_start, (w * 2, h))
for t, k, a, b in res: vw.write(np.hstack([a, b]))
vw.release()
for k in range(len(PLAN)):   # one still from the middle of every segment
    seg = [r for r in res if r[1] == k]
    if not seg: continue
    t, _, a, b = seg[len(seg) // 2]; s = np.hstack([a, b])
    cv2.putText(s, f"{PLAN[k][3][:40]} | t={t:.1f}s | left=real right=EyeLock", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
    cv2.imwrite(f"{out}/still_{k}.jpg", s)
print(f"done: {out}/side_by_side.mp4 + {len(PLAN)} stills | status {pipe.status}")

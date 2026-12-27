#!/usr/bin/env python3
"""EyeLock Snapshot - live eye contact while you read on screen.
Start: a white full-screen prompt asks you to look INTO THE CAMERA for 4 s (your own real camera-look eyes are saved),
then it runs in the background and sends the corrected video to 'OBS Virtual Camera' (pick it in Meet / Teams).
Your real eyes show when you blink or look far away (desk, room); while reading on screen your saved camera-look is used.
  python live/eyelock_snapshot.py run [--camera 1] [--preview] [--no-virtual] [--video file.mp4]
"""
import argparse, os, sys, time, threading
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bench")); sys.path.insert(0, ROOT)


def find_real_camera(max_index=4):   # same trick as live/eyelock.py: the idle OBS virtual cam sends a static frame
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened(): continue
        fr = [f.astype(np.int16) for ok, f in (cap.read() for _ in range(15)) if ok]; cap.release()
        if len(fr) >= 5 and max(np.abs(fr[-1] - fr[j]).max() for j in range(len(fr) - 1)) > 8: return i
    sys.exit("No live camera found (lid open? camera permission for Terminal/VS Code?)")


def calibration_frames(cap, secs=4.0, show=True):
    """Dim grey full-screen prompt (same light as a normal call - a white screen made bright, glassy eyes) with an arrow to the camera; returns the frames of the camera look."""
    try:
        import tkinter as tk; r = tk.Tk(); SW, SH = r.winfo_screenwidth(), r.winfo_screenheight(); r.destroy()
    except Exception: SW, SH = 1440, 900
    win = "EyeLock calibration"
    if show: cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    frames = []
    for phase, dur in (("ready", 2.5), ("look", secs)):
        t0 = time.time()
        while time.time() - t0 < dur:
            ok, f = cap.read()
            if ok and phase == "look": frames.append(f)
            if show:
                im = np.full((SH, SW, 3), 70, np.uint8); cv2.arrowedLine(im, (SW // 2, SH // 2), (SW // 2, 60), (255, 255, 255), 22, tipLength=.2); cv2.circle(im, (SW // 2, 30), 22, (255, 255, 255), -1)
                msg = "Get ready: look INTO THE CAMERA (top of screen)" if phase == "ready" else "Look INTO THE CAMERA now - keep your eyes open naturally"
                cv2.putText(im, msg, (60, SH // 2 + 90), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
                cv2.putText(im, f"{dur - (time.time() - t0):.0f}", (60, SH // 2 + 170), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
                cv2.imshow(win, im); cv2.waitKey(1)
    if show:
        cv2.destroyWindow(win)
        for _ in range(5): cv2.waitKey(1)
    return frames


def cmd_run(a):
    from eye_snapshot import EyeSnap
    import eyelock_ours as O
    if a.video: cap = cv2.VideoCapture(a.video)
    else:
        idx = a.camera if a.camera >= 0 else find_real_camera()
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION); cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
        if not cap.isOpened(): sys.exit("Cannot open camera")
    euro = tuple(float(x) for x in os.environ.get("SNAP_EURO", "3.0,1.0").split(",")) if os.environ.get("SNAP_EURO", "") != "off" else None
    snap = EyeSnap(O.LANDMARKER, fps=30.0, video=True, euro=euro)   # corners follow the face with <1 px lag (old 1.5,0.05 lagged up to 8 px)
    cal = [cap.read()[1] for _ in range(int(a.cal_frames))] if a.video else calibration_frames(cap, show=not a.no_prompt)
    if a.save_raw and cal:
        cw = cv2.VideoWriter(a.save_raw.replace(".mp4", "_cal.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (cal[0].shape[1], cal[0].shape[0]))
        for f in cal:
            if f is not None: cw.write(f)
        cw.release()
    n_ok = snap.calibrate([f for f in cal if f is not None])
    if n_ok == 0: sys.exit("calibration failed: no face / eyes found while looking at the camera - try again with more light")
    print(f"eyelock-snapshot: calibrated ({len(snap.lib)} camera look kept of {len(cal)} frames)", flush=True)
    if a.video: cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # test mode: output lines up frame-by-frame with the input file
    ok, frame = cap.read()
    if not ok: sys.exit("Camera returned no frames")
    h, w = frame.shape[:2]; cam = None
    if not a.no_virtual:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(w, h, 30, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
        print(f"eyelock-snapshot: publishing {w}x{h} to {cam.device}", flush=True)
    latest = {"f": frame, "id": 1}
    if a.video: cap.set(cv2.CAP_PROP_POS_FRAMES, 0); latest["id"] = 0
    if not a.video:
        def reader():   # keep grabbing so processing always works on the newest frame (no growing delay)
            while True:
                ok_, fr = cap.read()
                if ok_: latest["f"], latest["id"] = fr, latest["id"] + 1
        threading.Thread(target=reader, daemon=True).start()
    n, t0, stats, seen, ms = 0, time.time(), {}, 0, []
    out_writer = None; raw_writer = None; dbg = []
    import signal; signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # eyes-snap off -> close the saved videos cleanly
    try:
        while True:
            if a.video:
                ok, fr = cap.read()
                if not ok: break
                latest["f"], latest["id"] = fr, latest["id"] + 1
            if latest["id"] == seen: time.sleep(.002); continue
            seen, frame = latest["id"], latest["f"]
            t1 = time.time(); out = snap.process(frame); ms.append((time.time() - t1) * 1000)
            st = snap.status.split("+")[0]; stats[st] = stats.get(st, 0) + 1
            if snap.dbg is not None: dbg.append(snap.dbg)
            if cam: cam.send(out)
            if a.save:
                if out_writer is None: out_writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                out_writer.write(out)
            if a.save_raw:
                if raw_writer is None: raw_writer = cv2.VideoWriter(a.save_raw, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                raw_writer.write(frame)
            if a.preview:
                cv2.imshow("eyelock-snapshot (left original | right corrected)  q=quit", np.hstack([frame, out])[::2, ::2])
                if cv2.waitKey(1) & 0xFF == ord("q"): break
            n += 1
            if time.time() - t0 >= 5:
                print(f"fps {n / (time.time() - t0):.1f}  proc {np.mean(ms):.0f} ms (p95 {np.percentile(ms, 95):.0f})  " + "  ".join(f"{k}:{v}" for k, v in stats.items()), flush=True)
                if dbg: D = np.array(dbg); print("   median dPitch %.1f dYaw %.1f lids %.2f gaze %.1f" % tuple(np.median(D, 0)), flush=True)
                n, t0, stats, ms, dbg = 0, time.time(), {}, [], []
    finally:
        if out_writer: out_writer.release()
        if raw_writer: raw_writer.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run"]); ap.add_argument("--camera", type=int, default=-1)
    ap.add_argument("--preview", action="store_true"); ap.add_argument("--no-virtual", action="store_true"); ap.add_argument("--no-prompt", action="store_true")
    ap.add_argument("--video", help="test on a recorded file instead of the camera"); ap.add_argument("--cal-frames", default=120)
    ap.add_argument("--save", help="also save the corrected video here")
    ap.add_argument("--save-raw", help="also save the raw camera video here (+ <name>_cal.mp4 with the calibration frames) for offline checks")
    a = ap.parse_args(); cmd_run(a)


if __name__ == "__main__":
    main()

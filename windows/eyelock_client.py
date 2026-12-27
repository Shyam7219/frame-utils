#!/usr/bin/env python3
"""EyeLock remote-camera client (runs on Windows; also works on macOS for testing).

Captures THIS computer's webcam -> sends frames to the EyeLock engine on the Mac -> receives the
eye-contact-corrected frames -> publishes them as "OBS Virtual Camera" for Meet/Zoom/Teams.
If the Mac is unreachable, the plain camera is passed through so the meeting video never freezes.

Usage:  python eyelock_client.py --mac 192.168.1.20            (port 8766 by default)
        python eyelock_client.py --mac 192.168.1.20 --camera 1 (pick a different webcam)
"""
import argparse, socket, struct, sys, threading, time, platform
import numpy as np, cv2

IS_WIN = platform.system() == "Windows"


def fast_mode(cap, w, h):
    """Most Windows webcams give 1280x720 at only ~15 fps in their default (YUY2) mode, but 30 fps in MJPG."""
    if IS_WIN:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h); cap.set(cv2.CAP_PROP_FPS, 30)


def open_camera(index, w, h):
    backend = cv2.CAP_DSHOW if IS_WIN else (cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY)
    if index < 0:  # auto: first camera whose picture is alive (skips the idle, static OBS Virtual Camera)
        for i in range(5):
            cap = cv2.VideoCapture(i, backend)
            if not cap.isOpened():
                continue
            fast_mode(cap, w, h)
            fr = [cap.read()[1] for _ in range(12)]
            fr = [f.astype(np.int16) for f in fr if f is not None]
            if len(fr) >= 5 and max(np.abs(fr[-1] - f).max() for f in fr[:-1]) > 8:
                print(f"camera: using index {i}", flush=True)
                return cap
            cap.release()
        sys.exit("No live webcam found. Close other apps using the camera, or pass --camera N")
    cap = cv2.VideoCapture(index, backend)
    fast_mode(cap, w, h)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {index}")
    return cap


def recv_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mac", required=True, help="Mac IP address (port optional, default 8766)")
    ap.add_argument("--camera", type=int, default=-1, help="webcam index, -1 = auto")
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--inflight", type=int, default=3, help="frames on the way at once (more = smoother, slightly more delay)")
    ap.add_argument("--quality", type=int, default=85, help="JPEG quality sent to the Mac")
    ap.add_argument("--no-vcam", action="store_true", help="don't publish a virtual camera (testing)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (testing)")
    a = ap.parse_args()
    host, _, port = a.mac.replace("http://", "").strip("/").partition(":")
    port = int(port) if port and port.isdigit() else 8766
    if port == 8765:
        port = 8766  # 8765 is the old browser stream; the engine listens on 8766

    cap = open_camera(a.camera, a.width, a.height)
    ok, first = cap.read()
    if not ok:
        sys.exit("Camera returned no picture")
    H, W = first.shape[:2]
    vcam = None
    if not a.no_vcam:
        import pyvirtualcam
        vcam = pyvirtualcam.Camera(W, H, 30, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
        print(f"virtual camera: {vcam.device} {W}x{H} -> choose it in Meet/Zoom/Teams", flush=True)

    latest = {"f": first, "id": 0}
    stop = threading.Event()

    def grab():
        while not stop.is_set():
            ok_, f = cap.read()
            if ok_:
                latest["f"], latest["id"] = f, latest["id"] + 1
    threading.Thread(target=grab, daemon=True).start()

    t_start = time.time()
    while not stop.is_set():
        # ---- connect (pass the plain camera through while the Mac is not reachable)
        try:
            s = socket.create_connection((host, port), timeout=3)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); s.settimeout(5)
            print(f"connected to EyeLock engine at {host}:{port}", flush=True)
        except OSError:
            print(f"Mac engine not reachable at {host}:{port} - showing normal camera; retrying...", flush=True)
            t_end = time.time() + 2
            while time.time() < t_end:
                if vcam: vcam.send(latest["f"]); vcam.sleep_until_next_frame()
                else: time.sleep(1 / 30)
            if a.seconds and time.time() - t_start > a.seconds: break
            continue
        inflight, sent_t, lock = [0], {}, threading.Lock()
        lat, n, t0 = [], 0, time.time()

        def sender():
            seen, seq = -1, 0
            try:
                while not stop.is_set():
                    if latest["id"] == seen or inflight[0] >= a.inflight:
                        time.sleep(.002); continue
                    seen = latest["id"]
                    ok_, jpg = cv2.imencode(".jpg", latest["f"], [cv2.IMWRITE_JPEG_QUALITY, a.quality])
                    data = jpg.tobytes()
                    with lock:
                        inflight[0] += 1; sent_t[seq] = time.time()
                    s.sendall(struct.pack(">I", len(data)) + data); seq += 1
            except OSError:
                pass
        th = threading.Thread(target=sender, daemon=True); th.start()
        rseq = 0
        try:
            while not stop.is_set():
                size = struct.unpack(">I", recv_exact(s, 4))[0]
                out = cv2.imdecode(np.frombuffer(recv_exact(s, size), np.uint8), cv2.IMREAD_COLOR)
                with lock:
                    inflight[0] -= 1; lat.append(time.time() - sent_t.pop(rseq, time.time()))
                rseq += 1
                if out is not None and vcam:
                    if out.shape[:2] != (H, W):
                        out = cv2.resize(out, (W, H))
                    vcam.send(out)
                n += 1
                if time.time() - t0 >= 5:
                    print(f"fps {n / (time.time() - t0):.1f}   delay {1000 * np.median(lat):.0f} ms (camera -> Mac -> back)", flush=True)
                    lat, n, t0 = [], 0, time.time()
                if a.seconds and time.time() - t_start > a.seconds:
                    stop.set()
        except (OSError, ConnectionError):
            print("connection to Mac lost - showing normal camera; reconnecting...", flush=True)
        finally:
            s.close()
    cap.release()


if __name__ == "__main__":
    main()

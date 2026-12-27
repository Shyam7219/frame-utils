"""SaccadeJS (de Leeuw lab, 2,003 Prolific webcam participants, 144-dot 16x9 grid, fixation-only clips) -> raw per-person patches.

Streams each participant's contiguous block of .webm clips out of the Zenodo zips with one HTTP Range request (no full download,
Zenodo caps ~0.5 MB/s per connection -> many people in parallel), then per clip takes 2 fixation frames and stores:
  FAZE 256x64 two-eye patch (jpg), Rn, head pose, target (x%, y%), camera-space gaze from TWO estimators (ours + ETH-XGaze).
Labels are made later by finalize_saccadejs.py (per-person grid fit, sign check, gates) - nothing is trusted here.

  .venv/bin/python train/saccadejs_pipeline.py [--heldout] [--limit N] [--dl 16] [--workers 3]
  -> data_raw/saccadejs/raw/<pid>.npz   (token in data_raw/saccadejs/.token, never logged)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_v, "1")   # many single-thread workers beat a few oversubscribed ones
import sys, io, json, time, math, glob, zipfile, struct, queue, threading, tempfile, traceback, urllib.request
import numpy as np, multiprocessing as mp_
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R); sys.path.insert(0, f"{R}/train")
D = f"{R}/data_raw/saccadejs"; RAW = f"{D}/raw"; BLK = f"{D}/blk"; os.makedirs(RAW, exist_ok=True); os.makedirs(BLK, exist_ok=True)
TOK = open(f"{D}/.token").read().strip() if os.path.exists(f"{D}/.token") else os.environ["SJ_TOKEN"]
def url(f): return f"https://zenodo.org/records/23817713/files/{f}?download=1&token={TOK}"
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def central(archive):
    """pid -> list of (name, header_offset, size) for one zip (cached)."""
    c = f"{D}/cd_{archive}.json"
    if os.path.exists(c): return json.load(open(c))
    from rzip import R as RZ
    for k in range(5):
        try: z = zipfile.ZipFile(io.BufferedReader(RZ(url(archive)), 1 << 20)); break
        except Exception as e: log("central retry", archive, str(e)[:80]); time.sleep(20)
    out = {}
    for i in z.infolist():
        p = i.filename.split("/")
        if len(p) == 3 and p[2].endswith(".webm"):
            assert i.compress_type == 0, "expected stored entries"
            out.setdefault(p[1], []).append((p[2], i.header_offset, i.compress_size))
    json.dump(out, open(c, "w")); return out


def fetch(archive, ents, dst):
    a = min(e[1] for e in ents); b = max(e[1] + 30 + len(e[0]) + 200 + e[2] for e in ents)   # generous tail for name/extra
    for k in range(8):
        try:
            r = urllib.request.Request(url(archive), headers={"Range": f"bytes={a}-{b}"})
            d = urllib.request.urlopen(r, timeout=300).read()
            if len(d) < b - a - 1000: raise IOError(f"short read {len(d)} / {b - a}")
            break
        except Exception as e:
            log("fetch retry", os.path.basename(dst), k, str(e)[:100]); time.sleep(15 * (k + 1))
    else: return False
    clips = {}
    for name, off, sz in ents:
        o = off - a; assert d[o:o + 4] == b"PK\x03\x04", "bad local header"
        n, x = struct.unpack("<HH", d[o + 26:o + 30]); s = o + 30 + n + x; clips[name] = d[s:s + sz]
    np.savez(dst + ".tmp.npz", **{k: np.frombuffer(v, np.uint8) for k, v in clips.items()}); os.replace(dst + ".tmp.npz", dst)
    return True


# ------------------------------------------------------------------ worker (separate process)
W = {}
def winit():
    import torch, torchvision, torch.nn as nn, onnxruntime as ort, cv2
    import eyelock_ours as O
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    torch.set_num_threads(1); cv2.setNumThreads(1)
    gm = torchvision.models.resnet18(); gm.fc = nn.Linear(512, 2); gm.load_state_dict(torch.load(f"{R}/train/outputs/gaze/gaze_best.pt", map_location="cpu")); gm.eval()
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    W.update(O=O, gm=gm, torch=torch, ex=ort.InferenceSession(f"{R}/benchdata/eth_xgaze_resnet18.onnx", so, providers=["CPUExecutionProvider"]),
             lmk=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=O.LANDMARKER), running_mode=vision.RunningMode.IMAGE, num_faces=1)))


FACE_CENTRE = np.array([0., 28., -6.]); MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
def vec(a): p, y = a; return np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])
def ang(v): return np.array([math.asin(np.clip(v[1], -1, 1)), math.atan2(v[0], v[2])])


def process(args):
    pid, blk, out = args
    try:
        import cv2, mediapipe as mp
        if not W: winit()
        O, gm, torch, ex, lmk = W["O"], W["gm"], W["torch"], W["ex"], W["lmk"]
        z = np.load(blk); X, RN, HD, TG, CA, CB, EAR = [], [], [], [], [], [], []
        tmp = tempfile.mkdtemp(dir=BLK)
        for name in z.files:
            parts = name[:-5].split("_"); tx, ty = float(parts[-2]), float(parts[-1]); ph = parts[1] if len(parts) == 4 else ""
            fn = f"{tmp}/c.webm"; open(fn, "wb").write(z[name].tobytes())
            c = cv2.VideoCapture(fn); fr = []
            while True:
                ok, im = c.read()
                if not ok: break
                fr.append(im)
            c.release()
            if len(fr) < 3: continue
            for fi in sorted({int(len(fr) * 0.4), int(len(fr) * 0.8)}):
                im = fr[min(fi, len(fr) - 1)]; H, Wd = im.shape[:2]; rgb = np.ascontiguousarray(im[:, :, ::-1])
                r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not r.face_landmarks: continue
                p = np.array([[q.x * Wd, q.y * H] for q in r.face_landmarks[0]], np.float32); p68 = p[O.MP68]
                ear = min(np.linalg.norm(p[159] - p[145]) / max(np.linalg.norm(p[33] - p[133]), 1e-3), np.linalg.norm(p[386] - p[374]) / max(np.linalg.norm(p[362] - p[263]), 1e-3))
                if ear < 0.12: continue   # blink
                fo = 0.85 * Wd; K = np.array([[fo, 0, Wd / 2], [0, fo, H / 2], [0, 0, 1.]])
                ok, rvec, tvec = cv2.solvePnP(O.ANCHORS, p68[O.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
                if not ok: continue
                Rh, _ = cv2.Rodrigues(rvec)
                def norm(cc, foc, size):
                    d = np.linalg.norm(cc); fwd = cc / d; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down); right = np.cross(down, fwd); right /= np.linalg.norm(right)
                    Rn = np.stack([right, down, fwd]); C = np.array([[foc, 0, size[0] / 2], [0, foc, size[1] / 2], [0, 0, 1.]])
                    return Rn, cv2.warpPerspective(rgb, C @ np.diag([1, 1, 600 / d]) @ Rn @ np.linalg.inv(K), size)
                lm = (Rh @ O.ANCHORS.T).T + tvec.T; Rn, patch = norm(lm[10:12].mean(0), 1300, (256, 64))
                Rf, face = norm(Rh @ FACE_CENTRE + tvec.reshape(3), 960, (224, 224))
                with torch.no_grad(): a = gm(torch.from_numpy(((patch.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None])).numpy()[0]
                pe, ye = ex.run(None, {"image": ((face.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
                gb = Rf.T @ np.array([-math.cos(pe) * math.sin(ye), -math.sin(pe), -math.cos(pe) * math.cos(ye)]); ga = -Rn.T @ vec(a)
                hm = Rn @ Rh
                X.append(cv2.imencode(".jpg", patch[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()); RN.append(Rn)
                HD.append([math.asin(hm[1, 2]), math.atan2(hm[0, 2], hm[2, 2])]); TG.append([tx, ty, float(ph == "2")]); CA.append(ang(-ga)); CB.append(ang(-gb)); EAR.append(ear)
        os.system(f"rm -rf '{tmp}'")
        if len(X) < 50: np.savez(out, empty=np.array(len(X))); return pid, len(X)
        np.savez(out + ".tmp.npz", jpg=np.array(X, dtype=object), Rn=np.array(RN, np.float32), head=np.array(HD, np.float32), tgt=np.array(TG, np.float32),
                 ca=np.array(CA, np.float32), cb=np.array(CB, np.float32), ear=np.array(EAR, np.float32))
        os.replace(out + ".tmp.npz", out); return pid, len(X)
    except Exception:
        return pid, "ERR " + traceback.format_exc()[-300:]
    finally:
        try: os.remove(blk)
        except OSError: pass


def main():
    held = "--heldout" in sys.argv; ar = sys.argv
    lim = int(ar[ar.index("--limit") + 1]) if "--limit" in ar else 10 ** 9
    ndl = int(ar[ar.index("--dl") + 1]) if "--dl" in ar else 16; nw = int(ar[ar.index("--workers") + 1]) if "--workers" in ar else 3
    idx = [l.strip().split(",") for l in open(f"{D}/saccadejs-{'heldout' if held else 'training'}-videos-index.csv")][1:]
    if "--pids-file" in ar: want = set(open(ar[ar.index("--pids-file") + 1]).read().split()); idx = [r for r in idx if r[1] in want]
    if "--skip-file" in ar: skip = set(open(ar[ar.index("--skip-file") + 1]).read().split()); idx = [r for r in idx if r[1] not in skip]
    todo = [(c, p, a) for c, p, a in idx if not os.path.exists(f"{RAW}/{p}.npz")][:lim]
    log("todo", len(todo), "people; done already", len(glob.glob(f"{RAW}/*.npz")))
    cds = {}
    for a in sorted({a for _, _, a in todo}): cds[a] = central(a); log("central dir", a, len(cds[a]), "people")
    q = queue.Queue(maxsize=ndl * 2); stats = dict(dl=0, ok=0, bad=0, frames=0); t0 = time.time()

    def dl_worker(items):
        for c, p, a in items:
            ents = cds[a].get(p)
            if not ents: log("not in zip", p); continue
            if os.path.exists(f"{RAW}/{p}.npz"): continue   # done meanwhile (e.g. by a Kaggle helper)
            blk = f"{BLK}/{p}.npz"
            if fetch(a, ents, blk): stats["dl"] += 1; q.put((p, blk, f"{RAW}/{p}.npz"))
    th = [threading.Thread(target=dl_worker, args=(todo[i::ndl],), daemon=True) for i in range(ndl)]
    for t in th: t.start()
    ctx = mp_.get_context("spawn")
    with ctx.Pool(nw, initializer=winit) as pool:
        pend = []
        while True:
            alive = any(t.is_alive() for t in th)
            while not q.empty() and len(pend) < nw * 3: pend.append(pool.apply_async(process, (q.get(),)))
            done = [r for r in pend if r.ready()]
            for r in done:
                pid, n = r.get(); pend.remove(r)
                if isinstance(n, str): stats["bad"] += 1; log("ERR", pid, n)
                else: stats["ok"] += 1; stats["frames"] += n
                if (stats["ok"] + stats["bad"]) % 25 == 0:
                    el = time.time() - t0; log(f"progress {stats} | {el / 60:.0f} min | {(stats['ok'] + stats['bad']) / el * 3600:.0f} people/h")
            if not alive and q.empty() and not pend: break
            time.sleep(1)
    log("DONE", stats)


if __name__ == "__main__":
    main()

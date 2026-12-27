"""Stream the unofficial GazeCapture copy (yuhanwang030409/gazecapture-processed, 3 parts, 22 GB tar.gz) ONCE and keep only
every KEEP-th face crop + all metadata (meta/, manifest.jsonl, which sit at the end of the archive). Disk is tight, so the full archive is
never stored. A dropped connection resumes at the same byte (HTTP Range), so the gzip stream continues unbroken.
Research use only (original GazeCapture licence); nothing is redistributed.

  .venv/bin/python train/gc_stream.py   -> data_raw/gc/ (faces/<subject>/<frame>.jpg, meta/, manifest.jsonl)
"""
import io, os, sys, time, tarfile, hashlib, urllib.request
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{R}/data_raw/gc"; os.makedirs(OUT, exist_ok=True)
BASE = "https://huggingface.co/datasets/yuhanwang030409/gazecapture-processed/resolve/main/gazecapture.tar.gz.part-"
PARTS = [("aa", 8589934592, "a8caa322cbf613e3f886d4f1a46f8201"), ("ab", 8589934592, "da973ef4723b10b60feba0adae7d1b57"), ("ac", 6466639901, "03a82392d7e771cdfdd2f992e5647273")]
KEEP = int(os.environ.get("KEEP", "4"))


class Chain(io.RawIOBase):
    """The 3 parts as one byte stream; reconnects with Range on errors; md5 of every part is checked as it streams."""
    def __init__(s): s.i, s.pos, s.r, s.md5, s.t0, s.done = 0, 0, None, hashlib.md5(), time.time(), 0
    def readable(s): return True
    def _open(s):
        for a in range(30):
            try:
                s.r = urllib.request.urlopen(urllib.request.Request(BASE + PARTS[s.i][0], headers={"Range": f"bytes={s.pos}-"}), timeout=60); return
            except Exception as e: print("reconnect", PARTS[s.i][0], s.pos, e, flush=True); time.sleep(min(60, 5 * (a + 1)))
        raise RuntimeError("download failed")
    def readinto(s, b):
        while s.i < len(PARTS):
            if s.pos >= PARTS[s.i][1]:
                ok = s.md5.hexdigest() == PARTS[s.i][2]; print(f"part {PARTS[s.i][0]} done, md5 {'OK' if ok else 'MISMATCH'}", flush=True)
                if not ok: raise RuntimeError("md5 mismatch: corrupt download")
                s.i, s.pos, s.r, s.md5 = s.i + 1, 0, None, hashlib.md5(); continue
            if s.r is None: s._open()
            try: d = s.r.read(min(len(b), 1 << 20))
            except Exception as e: print("read error, resuming", e, flush=True); s.r = None; continue
            if not d: s.r = None; continue
            n = len(d); b[:n] = d; s.pos += n; s.md5.update(d); s.done += n
            if s.done // (500 << 20) != (s.done - n) // (500 << 20): print(f"{s.done / 1e9:.1f} GB streamed, {s.done / 1e6 / (time.time() - s.t0):.1f} MB/s", flush=True)
            return n
        return 0


t = tarfile.open(fileobj=io.BufferedReader(Chain(), 1 << 22), mode="r|gz"); kept = 0
for m in t:
    if not m.isfile(): continue
    p = m.name.split("/")   # gazecapture/<subject>/face/<frame>.jpg | gazecapture/meta/<subject>/x.json | gazecapture/manifest.jsonl
    if p[1] == "meta" or p[-1] == "manifest.jsonl": d = os.path.join(OUT, *p[1:])
    elif len(p) == 4 and p[2] == "face" and int(p[3][:5]) % KEEP == 0: d = os.path.join(OUT, "faces", p[1], p[3]); kept += 1
    else: continue
    os.makedirs(os.path.dirname(d), exist_ok=True); open(d, "wb").write(t.extractfile(m).read())
print("GC STREAM DONE, face crops kept:", kept, flush=True)

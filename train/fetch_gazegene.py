"""Fetch only the needed files out of GazeGene's split zip on Hugging Face (28.7 GB) with HTTP range requests.

The zip is split (z01..z04 + .zip). Each central-directory entry stores (disk number, offset in that disk),
so absolute position = sum(sizes of earlier parts) + offset. We read the central directory from the last part,
then fetch individual members by range. Needs HF_TOKEN (gated dataset: accept the terms on the dataset page first).

  python train/fetch_gazegene.py index  OUTDIR                 # central directory -> OUTDIR/index.json
  python train/fetch_gazegene.py get    OUTDIR REGEX [--max-per-dir N]   # fetch members whose path matches REGEX
"""
import os, sys, re, json, zlib, struct, random, argparse
from concurrent.futures import ThreadPoolExecutor
import requests

REPO = "https://huggingface.co/datasets/vigil1917/GazeGene/resolve/main/GazeGene_Faces/"
PARTS = ["GazeGene_FaceCrops.z01", "GazeGene_FaceCrops.z02", "GazeGene_FaceCrops.z03", "GazeGene_FaceCrops.z04", "GazeGene_FaceCrops.zip"]


def token():
    t = os.environ.get("HF_TOKEN", "")
    if not t:
        envf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
        for l in open(envf):
            if l.startswith("HF_TOKEN="): t = l.split("=", 1)[1].strip()
    if not t: sys.exit("HF_TOKEN is empty in .env")
    return t


S = requests.Session(); S.headers["Authorization"] = f"Bearer {token()}"


def sizes():
    out = []
    for p in PARTS:
        r = S.head(REPO + p, allow_redirects=True); r.raise_for_status(); out.append(int(r.headers["Content-Length"]))
    return out


def rng(part, a, n):
    r = S.get(REPO + PARTS[part], headers={"Range": f"bytes={a}-{a + n - 1}"}, allow_redirects=True, timeout=120); r.raise_for_status()
    assert len(r.content) == n, (part, a, n, len(r.content)); return r.content


class V:  # virtual concatenation of the parts
    def __init__(self, sz): self.sz = sz; self.start = [sum(sz[:i]) for i in range(len(sz))]
    def read(self, disk, off, n):
        out = b""; d, o = disk, off
        while n > 0:
            if o >= self.sz[d]: d, o = d + 1, o - self.sz[d]; continue
            k = min(n, self.sz[d] - o); out += rng(d, o, k); n -= k; d, o = d + 1, 0
        return out


def index(outdir):
    sz = sizes(); v = V(sz); last = len(PARTS) - 1; tail = rng(last, max(0, sz[last] - 200000), min(200000, sz[last]))
    e = tail.rfind(b"PK\x05\x06"); _, disk, cd_disk, _, n, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[e:e + 22])
    if n == 0xFFFF or cd_off == 0xFFFFFFFF or cd_disk == 0xFFFF:
        l = tail.rfind(b"PK\x06\x07"); _, z64disk, z64off, _ = struct.unpack("<IIQI", tail[l:l + 20])
        z = v.read(z64disk, z64off, 56); _, _, _, _, _, cd_disk, _, n, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", z)
    cd = v.read(cd_disk, cd_off, cd_size); ents, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        (_, _, _, _, meth, _, _, _, csz, usz, nl, xl, cl, dsk, _, _, lho) = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nl].decode("utf8", "replace"); x = cd[p + 46 + nl:p + 46 + nl + xl]; q = 0
        while q + 4 <= len(x):
            hid, hl = struct.unpack("<HH", x[q:q + 4]); body = x[q + 4:q + 4 + hl]
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (len(body) // 8), body[:len(body) // 8 * 8])); rest = body[len(body) // 8 * 8:]
                if usz == 0xFFFFFFFF: usz = vals.pop(0)
                if csz == 0xFFFFFFFF: csz = vals.pop(0)
                if lho == 0xFFFFFFFF: lho = vals.pop(0)
                if dsk == 0xFFFF and len(rest) >= 4: dsk = struct.unpack("<I", rest[:4])[0]
            q += 4 + hl
        if not name.endswith("/"): ents.append(dict(name=name, meth=meth, csz=csz, usz=usz, disk=dsk, off=lho))
        p += 46 + nl + xl + cl
    os.makedirs(outdir, exist_ok=True); json.dump(dict(sizes=sz, entries=ents), open(f"{outdir}/index.json", "w"))
    print(len(ents), "members;", sum(e["usz"] for e in ents) / 1e9, "GB uncompressed; examples:", [e["name"] for e in ents[:5]])


def get(outdir, pattern, max_per_dir):
    I = json.load(open(f"{outdir}/index.json")); v = V(I["sizes"]); rx = re.compile(pattern); random.seed(0)
    sel = [e for e in I["entries"] if rx.search(e["name"]) and not os.path.exists(os.path.join(outdir, e["name"]))]
    if max_per_dir:
        by = {}
        for e in sel: by.setdefault(os.path.dirname(e["name"]), []).append(e)
        sel = [e for g in by.values() for e in (random.sample(g, max_per_dir) if len(g) > max_per_dir else g)]
    print("fetching", len(sel), "members,", round(sum(e["csz"] for e in sel) / 1e9, 2), "GB", flush=True)
    def one(e):
        h = v.read(e["disk"], e["off"], 30); nl, xl = struct.unpack("<HH", h[26:30]); data = v.read(e["disk"], e["off"] + 30 + nl + xl, e["csz"]) if e["csz"] else b""
        data = zlib.decompress(data, -15) if e["meth"] == 8 else data
        assert e["meth"] in (0, 8), ("compression", e["meth"], e["name"])
        p = os.path.join(outdir, e["name"]); os.makedirs(os.path.dirname(p), exist_ok=True); open(p + ".part", "wb").write(data); os.replace(p + ".part", p)
    done = 0
    with ThreadPoolExecutor(16) as ex:
        for _ in ex.map(one, sel):
            done += 1
            if done % 2000 == 0: print(done, "/", len(sel), flush=True)
    print("done", done)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("outdir"); ap.add_argument("pattern", nargs="?"); ap.add_argument("--max-per-dir", type=int, default=0)
    a = ap.parse_args()
    index(a.outdir) if a.cmd == "index" else get(a.outdir, a.pattern, a.max_per_dir)

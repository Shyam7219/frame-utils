"""Unseen-people webcam test frames: 4 full frames from each of N SaccadeJS HELD-OUT participants (never in any training set).
Eye contact needs no gaze label (the target is always "at the camera"), so only real frames are needed.
  .venv/bin/python train/build_sjtest.py [N=40]   -> data_raw/sjtest/<pid>_<k>.jpg
"""
import os, sys, random, tempfile
import numpy as np, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/train")
import saccadejs_pipeline as S
OUT = f"{R}/data_raw/sjtest"; os.makedirs(OUT, exist_ok=True)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    idx = [l.strip().split(",") for l in open(f"{S.D}/saccadejs-heldout-videos-index.csv")][1:]
    random.Random(7).shuffle(idx); cds = {}
    done = 0
    for c, p, a in idx:
        if done >= n: break
        if len([f for f in os.listdir(OUT) if f.startswith(p + "_")]) >= 4: done += 1; continue
        if a not in cds: cds[a] = S.central(a)
        ents = cds[a].get(p)
        if not ents: continue
        blk = f"{S.BLK}/test_{p}.npz"
        if not S.fetch(a, ents, blk): continue
        z = np.load(blk); names = sorted(z.files); pick = [names[int(i)] for i in np.linspace(0, len(names) - 1, 4)]
        tmp = tempfile.mkdtemp(dir=S.BLK); got = 0
        for k, nm in enumerate(pick):
            fn = f"{tmp}/c.webm"; open(fn, "wb").write(z[nm].tobytes()); cap = cv2.VideoCapture(fn); fr = []
            while True:
                ok, im = cap.read()
                if not ok: break
                fr.append(im)
            cap.release()
            if fr: cv2.imwrite(f"{OUT}/{p}_{k}.jpg", fr[len(fr) // 2], [cv2.IMWRITE_JPEG_QUALITY, 95]); got += 1
        os.system(f"rm -rf '{tmp}'"); os.remove(blk); done += got > 0
        S.log("test frames", p, got)
    print("people with test frames:", len({f.split('_')[0] for f in os.listdir(OUT)}))


if __name__ == "__main__":
    main()

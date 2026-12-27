"""SJTUgaze inventory (no training): download, extract, report structure, label columns, calibration files."""
import os, subprocess, glob, collections
def sh(c): print("+", c, flush=True); r = subprocess.run(c, shell=True, capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-1500:], flush=True); return r.stdout
T = "/kaggle/temp"; os.makedirs(T, exist_ok=True)
sh("pip -q install gdown rarfile openpyxl")
sh(f"cd {T} && gdown -q 1my3kzYLXZv34Xgrqv1UezUhkp4ZRv8_n -O SJTUgaze.rar; ls -la {T}")
sh("which unrar 7z bsdtar unar || (apt-get -qq update && apt-get -qq install -y unrar >/dev/null 2>&1 || apt-get -qq install -y p7zip-full >/dev/null 2>&1); which unrar 7z bsdtar")
sh(f"cd {T} && (unrar x -idq SJTUgaze.rar || 7z x -bd -y SJTUgaze.rar >/dev/null || bsdtar -xf SJTUgaze.rar); rm -f SJTUgaze.rar; du -sh {T}")
files = [f for f in glob.glob(f"{T}/**/*", recursive=True) if os.path.isfile(f)]
ext = collections.Counter(os.path.splitext(f)[1].lower() for f in files); print("FILES", len(files), dict(ext.most_common(12)))
dirs = collections.Counter(os.path.relpath(os.path.dirname(f), T).split(os.sep)[0] for f in files); print("TOP DIRS", dict(dirs))
print("SAMPLE PATHS", [os.path.relpath(f, T) for f in files[:12]])
print("NON-IMAGE FILES", [os.path.relpath(f, T) for f in files if not f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp"))][:60])
import cv2, pandas as pd
im = [f for f in files if f.lower().endswith((".jpg", ".png", ".jpeg"))]
for f in im[:3]: print("IMAGE", os.path.relpath(f, T), cv2.imread(f).shape)
for x in [f for f in files if f.endswith(".xlsx")][:2]:
    d = pd.read_excel(x); print("XLSX", os.path.relpath(x, T), d.shape); print(d.columns.tolist()); print(d.head(3).to_string()); print(d.describe().T.to_string())
open("/kaggle/working/probe_done.txt", "w").write("ok")

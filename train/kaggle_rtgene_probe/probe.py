import os, subprocess, glob, cv2
T = "/kaggle/temp"; os.makedirs(T, exist_ok=True)
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
sh(f"wget -q -O {T}/s007.tar 'https://zenodo.org/records/2529036/files/s007_glasses.tar?download=1'")
sh(f"tar -tf {T}/s007.tar | awk -F/ '{{print $1\"/\"$2\"/\"$3}}' | sort | uniq -c | head -40")
sh(f"mkdir -p {T}/x && tar -xf {T}/s007.tar -C {T}/x")
for f in glob.glob(f"{T}/x/**/*.txt", recursive=True)[:6]:
    print("==", f); print("".join(open(f).readlines()[:6]))
for d in sorted(set(os.path.dirname(p) for p in glob.glob(f"{T}/x/**/*.png", recursive=True) + glob.glob(f"{T}/x/**/*.jpg", recursive=True))):
    fs = sorted(glob.glob(d + "/*.png") + glob.glob(d + "/*.jpg")); im = cv2.imread(fs[0]); print(d, len(fs), fs[0].split("/")[-1], im.shape if im is not None else None)
for f in glob.glob(f"{T}/x/**/*", recursive=True):
    if os.path.isfile(f) and not f.endswith((".png", ".jpg")): print("file", f, os.path.getsize(f))
os.makedirs("/kaggle/working/samples", exist_ok=True)
for d in sorted(set(os.path.dirname(p) for p in glob.glob(f"{T}/x/**/*.png", recursive=True))):
    fs = sorted(glob.glob(d + "/*.png")); sh(f"cp '{fs[len(fs)//2]}' '/kaggle/working/samples/{d.replace(T + '/x/', '').replace('/', '_')}.png'")

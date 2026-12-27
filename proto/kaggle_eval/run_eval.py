"""Kaggle kernel: run the unified EyeLock scorecard (bench/unified) on a T4, so the Mac does no heavy compute.

Inputs : private dataset eyelock-eval-bundle (layout = repo paths, see upload_manifest.txt).
Outputs: /kaggle/working/unified/  (<cand>__<set>.json rows, <cand>.card.json, cmp_<A>__<B>.json, run.log)
Download them into logs/unified/ on the Mac and write numbers into logs/research_r11/eval_unified.md.
Candidates: edit CANDS below (or set env EVAL_CANDS="name=kind:arg;..."); model files must be in the bundle.
"""
import os, sys, glob, subprocess, shutil, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe==0.10.21", "onnxruntime-gpu", "h5py", "scikit-image"], check=False)

IN = next((os.path.dirname(os.path.dirname(os.path.dirname(p))) for p in glob.glob("/kaggle/input/**/bench/unified/scorecard.py", recursive=True)), None)
assert IN, "attach the eyelock-eval-bundle dataset"; W = "/kaggle/working"; ROOT = f"{W}/root"; OUT = f"{W}/unified"
# writable mirror of the bundle: code folders copied (python writes caches next to them), data folders symlinked
os.makedirs(ROOT, exist_ok=True)
for top in os.listdir(IN):
    src, dst = f"{IN}/{top}", f"{ROOT}/{top}"
    if os.path.exists(dst): continue
    if top in ("bench", "proto", "train"): shutil.copytree(src, dst)
    else: os.symlink(src, dst)
# logs/ must contain logs/geowarp (read by GeoWarp) - it is symlinked read-only, which is fine (only os.makedirs(exist_ok) on it)
os.environ.update(EYELOCK_ROOT=ROOT, EYELOCK_OUT=OUT, UNI_THREADS="4", UNI_GPU="1")
os.makedirs(OUT, exist_ok=True)

CANDS = os.environ.get("EVAL_CANDS", ";".join([
    "ident=identity",
    "mf5_acc1=onnx:models_ours/mf5_acc1.onnx",         # shipped model: must reproduce 6.98 / 10.57 on p13,p14 (sted / eth absolute)
    "mf11d_acc4m=onnx:models_ours/mf11d_acc4m.onnx",
    "mf11d_acc4=onnx:models_ours/mf11d_acc4.onnx",
    "geowarp=geowarp",
])).split(";")
CANDS = [c for c in CANDS if c.split("=", 1)[1].split(":", 1)[0] in ("identity", "geowarp") or os.path.exists(f"{ROOT}/{c.split(':', 1)[1]}")]
SETS = os.environ.get("EVAL_SETS", "mpii,shyam,video,stress,sj40"); PER = os.environ.get("EVAL_PER", "100")
SC = f"{ROOT}/bench/unified/scorecard.py"; log = open(f"{OUT}/run.log", "a")


def sh(args):
    t = time.time(); print(">>", " ".join(args), flush=True); log.write(">> " + " ".join(args) + "\n"); log.flush()
    r = subprocess.run([sys.executable, SC] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write(r.stdout[-20000:] + f"\n(exit {r.returncode}, {time.time() - t:.0f}s)\n"); log.flush(); print(r.stdout[-3000:], flush=True)


# 1) legacy protocol check (same frames as bench/ours_bench.py) - validation anchor
sh(["run", "--cand", "mf5_acc1_legacy=onnx:models_ours/mf5_acc1.onnx", "--sets", "mpii", "--pids", "p13,p14", "--per", "60"])
# 2) the full scorecard, one candidate at a time
for c in CANDS: sh(["run", "--cand", c, "--sets", SETS, "--per", PER])
# 3) paired comparisons against the shipped model and against the unedited input
names = [c.split("=", 1)[0] for c in CANDS]
for n in names:
    if n != "mf5_acc1": sh(["compare", "mf5_acc1", n, "--sets", SETS, "--per", PER])
print("done; outputs in", OUT)

"""Kaggle kernel: run the unified EyeLock scorecard (bench/unified) on a T4, so the Mac does no heavy compute.

Inputs : private dataset eyelock-eval-bundle (layout = repo paths, see upload_manifest.txt).
Outputs: /kaggle/working/unified/  (<cand>__<set>.json rows, <cand>.card.json, cmp_<A>__<B>.json, run.log)
Download them into logs/unified/ on the Mac and write numbers into logs/research_r11/eval_unified.md.
Candidates: edit CANDS below (or set env EVAL_CANDS="name=kind:arg;..."); model files must be in the bundle.
"""
import os, sys, glob, subprocess, shutil, time

for _pk in ("onnxruntime-gpu", "h5py", "scikit-image", "mediapipe>=0.10.30,<1"):
    _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pk], capture_output=True, text=True); print("pip", _pk, _r.returncode, _r.stderr[-300:], flush=True)
try: import onnxruntime as _o; print("ort", _o.__version__, _o.get_available_providers(), flush=True)
except Exception as _e:
    print("ort-gpu failed", _e, "-> cpu onnxruntime", flush=True); subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"])
print("inputs:", [p for p in glob.glob("/kaggle/input/**/*.onnx", recursive=True)], flush=True)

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
import glob as _g2
_C = lambda f: (_g2.glob("/kaggle/input/**/eyelock-eval-code/" + f, recursive=True) or _g2.glob("/kaggle/input/**/" + f, recursive=True))[0]   # small code dataset first
_X = (_g2.glob("/kaggle/input/**/r13gb_acc2.onnx", recursive=True) or [""])[0].rsplit("/", 1)[0]
if _X:
    shutil.copy(_C("adapters.py"), f"{ROOT}/bench/unified/adapters.py")   # adapter with the new 'flow' kind
    shutil.copy(_C("scorecard.py"), f"{ROOT}/bench/unified/scorecard.py")
    os.makedirs(f"{ROOT}/proto/r13_flow", exist_ok=True); shutil.copy(_C("train_flow.py"), f"{ROOT}/proto/r13_flow/train_flow.py")
    os.makedirs(f"{ROOT}/proto/r14_resynth", exist_ok=True); shutil.copy(_C("train_resynth.py"), f"{ROOT}/proto/r14_resynth/train_resynth.py")   # R14 ResynthNet for arch=resynth ckpts
    os.environ["UNI_FLOW_GN"] = f"{_X}/gaze_best.pt"
    CANDS = ["mf5_acc1=onnx:models_ours/mf5_acc1.onnx", "mf11d_acc4m=onnx:models_ours/mf11d_acc4m.onnx",
             f"r13gb_acc2=onnx:{_X}/r13gb_acc2.onnx", f"r13gb_acc4=onnx:{_X}/r13gb_acc4.onnx",
             f"flow4gn=flow:{_X}/flow_seed1_best.pt:gn", f"flow3gn=flow:{_X}/flow_seed2_best.pt:gn", f"flow4est=flow:{_X}/flow_seed1_best.pt",
             "m5c=cal:onnx:models_ours/mf5_acc1.onnx", "m11c=cal:onnx:models_ours/mf11d_acc4m.onnx",
             f"gb2c=cal:onnx:{_X}/r13gb_acc2.onnx", f"gb4c=cal:onnx:{_X}/r13gb_acc4.onnx",
             f"f4c=cal:flow:{_X}/flow_seed1_best.pt:gn", f"f3c=cal:flow:{_X}/flow_seed2_best.pt:gn", f"f4ec=cal:flow:{_X}/flow_seed1_best.pt",
             "geowarp=geowarp"]
_CX = (_g2.glob("/kaggle/input/**/flow_cx_best.pt", recursive=True) or [""])[0]   # columbia exact-pair flow run (dataset eyelock-eval-cx): score it vs flow3gn/flow4gn in one run
if _X and _CX:
    CANDS = ["mf5_acc1=onnx:models_ours/mf5_acc1.onnx", f"flow4gn=flow:{_X}/flow_seed1_best.pt:gn", f"flow3gn=flow:{_X}/flow_seed2_best.pt:gn",
             f"flowcxgn=flow:{_CX}:gn", f"flowcxgnnp=flow:{_CX}:gnnp", f"f3c=cal:flow:{_X}/flow_seed2_best.pt:gn", f"fcxc=cal:flow:{_CX}:gn"]
_CX2 = (_g2.glob("/kaggle/input/**/flow_cx2_best.pt", recursive=True) or [""])[0]   # v2 (bicubic + noise re-injection + lid-aperture loss): only the new ckpt + references
if _X and _CX2:
    CANDS = ["mf5_acc1=onnx:models_ours/mf5_acc1.onnx", f"flow3gn=flow:{_X}/flow_seed2_best.pt:gn", f"flowcx2gn=flow:{_CX2}:gn", f"fcx2c=cal:flow:{_CX2}:gn"]
_CX3 = (_g2.glob("/kaggle/input/**/flow_cx3_best.pt", recursive=True) or [""])[0]   # v3 (fresh matched noise + adversarial D + lid term) vs flow3gn / v1
if _X and _CX3:
    CANDS = [f"flow3gn=flow:{_X}/flow_seed2_best.pt:gn"] + ([f"flowcxgn=flow:{_CX}:gn"] if _CX else []) + [f"flowcx3gn=flow:{_CX3}:gn", f"fcx3c=cal:flow:{_CX3}:gn"]
_V4 = sorted(_g2.glob("/kaggle/input/**/flow_v10a*_best.pt", recursive=True) + _g2.glob("/kaggle/input/**/flow_v12b*_best.pt", recursive=True))   # P0a: v10a vs v12b replicate   # v4 candidates (dataset eyelock-eval-cx6, v6 ckpts)
if _X and _V4:
    CANDS = [f"flow3gn=flow:{_X}/flow_seed2_best.pt:gn"] + ([f"flowcx3gn=flow:{_CX3}:gn"] if _CX3 else []) + [f"{q.split('/')[-1][5:-8]}gn=flow:{q}:gn" for q in _V4]
_p = lambda a: a if a.startswith("/") else f"{ROOT}/{a}"
def _ok(c):
    k = c.split("=", 1)[1]
    while k.startswith("cal:"): k = k[4:]
    kind, _, arg = k.partition(":")
    if kind in ("identity", "geowarp"): return True
    return os.path.exists(_p(arg.split(":")[0] if kind == "flow" else arg))
CANDS = [c for c in CANDS if _ok(c)]
print("CANDS", CANDS, flush=True)
SETS = os.environ.get("EVAL_SETS", "mpii,shyam,video,stress,sj40"); PER = os.environ.get("EVAL_PER", "100")
SC = f"{ROOT}/bench/unified/scorecard.py"; log = open(f"{OUT}/run.log", "a")


def sh(args):
    t = time.time(); print(">>", " ".join(args), flush=True); log.write(">> " + " ".join(args) + "\n"); log.flush()
    r = subprocess.run([sys.executable, SC] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write(r.stdout[-20000:] + f"\n(exit {r.returncode}, {time.time() - t:.0f}s)\n"); log.flush(); print(r.stdout[-3000:], flush=True)


# 1) legacy protocol check (same frames as bench/ours_bench.py) - validation anchor
pass   # legacy anchor already validated in run 1
# 2) the full scorecard, one candidate at a time
for c in CANDS: sh(["run", "--cand", c, "--sets", SETS, "--per", PER])
# 3) paired comparisons against the shipped model and against the unedited input
names = [c.split("=", 1)[0] for c in CANDS]
for n in names:
    if n != "mf5_acc1": sh(["compare", "mf5_acc1", n, "--sets", SETS, "--per", PER])
if _CX and not _CX2: sh(["compare", "flow3gn", "flowcxgn", "--sets", SETS, "--per", PER])
print("done; outputs in", OUT)

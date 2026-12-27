"""Round 13 GAZE-BLIND: same crash-proof driver as train/make_multiface_driver.py, but it bakes proto/r13_gazeblind/inner_gazeblind.py.
usage: INNER_ENV={json} WARP=1 EXTRA_DS=... python proto/r13_gazeblind/make_gb_driver.py ACC SEED HOURS [me|nome]"""
import sys, os, json
acc, seed, hours = sys.argv[1], sys.argv[2], sys.argv[3]; with_me = (sys.argv[4] if len(sys.argv) > 4 else "me") == "me"
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
inner = open(f"{R}/proto/r13_gazeblind/inner_gazeblind.py").read()
inner = inner.replace('HOURS = float(os.environ.get("HOURS", "5.0"))', f'HOURS = float(os.environ.get("HOURS", "{hours}"))')
assert f'"{hours}"' in inner
import re; inner, n = re.subn(r'SEED = int\(os\.environ\.get\("SEED", "\d+"\)\)', f'SEED = int(os.environ.get("SEED", "{seed}"))', inner); assert n == 1, n
inner = inner.replace('RUN = os.environ.get("RUN", f"seed{SEED}")', 'RUN = os.environ.get("RUN", f"multiface_seed{SEED}")')
IENV = json.loads(os.environ.get("INNER_ENV", "{}"))   # round 4+: training switches baked into the script (Kaggle has no env vars)
if IENV: inner = inner.replace("import os, sys, math, time, json, random, subprocess, zipfile", "import os, sys, math, time, json, random, subprocess, zipfile\nos.environ.update(" + repr({k: str(v) for k, v in IENV.items()}) + ")", 1); assert "os.environ.update(" in inner
WARP = os.environ.get("WARP", "0") == "1"   # round 3+: warp output; older rounds stay pure redraw
inner = inner.replace('WARP = os.environ.get("WARP", "1") == "1"', f'WARP = {WARP}'); assert f'WARP = {WARP}' in inner; assert "multiface_seed" in inner
drv = f'''"""EyeLock multi-face redraw run: crash-proof driver (40-min chunks, fresh process, resume)."""
import os, subprocess, sys, time
open("/kaggle/temp_inner.py", "w").write({inner!r})
os.makedirs("/kaggle/temp", exist_ok=True); fails = 0
for attempt in range(40):
    if os.path.exists("/kaggle/temp/DONE"): break
    r = subprocess.run([sys.executable, "/kaggle/temp_inner.py"]); print(f"[driver] chunk {{attempt}} exit {{r.returncode}}", flush=True)
    if os.path.exists("/kaggle/temp/DONE"): break
    fails = 0 if r.returncode in (3, -9, 137) else fails + 1
    if fails >= 3: print("[driver] 3 crashes in a row -> stop", flush=True); break
print("[driver] finished", flush=True)
'''
u = open(f"{R}/.kaggle_user{acc}").read().strip(); SL = os.environ.get("KSLUG", "eyelock-r13-gazeblind"); d = f"{R}/proto/r13_gazeblind/{os.environ.get('KDIR', 'kaggle_gb_acc')}{acc}"; os.makedirs(d, exist_ok=True)
open(f"{d}/train_multiface.py", "w").write(drv)
json.dump(dict(id=f"{u}/{SL}", title=SL, code_file="train_multiface.py", language="python", kernel_type="script",
               is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[f"{u}/{x}" for x in os.environ.get("EXTRA_DS", "").split(",") if x] + ([f"{u}/eyelock-mydots"] + ([f"{u}/eyelock-gazenet"] if WARP else []) if with_me else []) + [f"{u}/eyelock-faces"], competition_sources=[], kernel_sources=[]),
          open(f"{d}/kernel-metadata.json", "w"))
import ast; ast.parse(drv); print("wrote", d)

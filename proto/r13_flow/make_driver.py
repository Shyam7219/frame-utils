"""Wrap proto/r13_flow/train_flow.py in the same crash-proof Kaggle driver as train/make_multiface_driver.py (40-min chunks, fresh process,
resume, /kaggle/temp/DONE). Writes proto/r13_flow/kaggle_acc{ACC}/{train_flow_driver.py, kernel-metadata.json}. Does NOT push.
usage: INNER_ENV='{"HOURS":"3","CAM_W":"0.3"}' EXTRA_DS=eyelock-eott .venv/bin/python proto/r13_flow/make_driver.py ACC SEED HOURS
Then (by the orchestrator / a human): kaggle kernels push -p proto/r13_flow/kaggle_acc{ACC}
Datasets: eyelock-gazenet (gaze_best.pt, training estimator for the gaze loss) is attached by default; add others via EXTRA_DS."""
import sys, os, json, ast
acc, seed, hours = sys.argv[1], sys.argv[2], sys.argv[3]
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(HERE))
inner = open(f"{HERE}/train_flow.py").read()
env = {"SEED": seed, "HOURS": hours, "RUN": f"flow_seed{seed}", **{k: str(v) for k, v in json.loads(os.environ.get("INNER_ENV", "{}")).items()}}
head = "import os, sys, math, time, json, random, subprocess, zipfile"
assert head in inner; inner = inner.replace(head, head + "\nos.environ.update(" + repr(env) + ")", 1)   # Kaggle has no env vars: bake them in
ast.parse(inner)
drv = f'''"""EyeLock R13 pixel-mover (flow) run: crash-proof driver (40-min chunks, fresh process, resume)."""
import os, subprocess, sys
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
ast.parse(drv)
u = os.environ.get("KUSER") or open(f"{R}/.kaggle_user{acc}").read().strip(); SL = os.environ.get("KSLUG", "eyelock-flow-train"); d = f"{HERE}/kaggle_acc{acc}"; os.makedirs(d, exist_ok=True)
open(f"{d}/train_flow_driver.py", "w").write(drv)
ds = [f"{u}/{x}" for x in (["eyelock-gazenet"] + [x for x in os.environ.get("EXTRA_DS", "").split(",") if x])]
json.dump(dict(id=f"{u}/{SL}", title=SL, code_file="train_flow_driver.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
               enable_internet=True, dataset_sources=ds, competition_sources=[], kernel_sources=[]), open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d, "datasets", ds)

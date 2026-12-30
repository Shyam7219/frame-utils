"""Two configs in ONE Kaggle T4x2 session: config k runs on GPU k (CUDA_VISIBLE_DEVICES=k), own TMP/OUT dirs, own crash-proof
chunk loop (40-min chunks, resume, DONE file). Writes proto/r14_resynth/kaggle_acc{ACC}/{train_flow_driver.py, kernel-metadata.json}. Does NOT push.
usage: ENV0='{...}' ENV1='{...}' KUSER=user KSLUG=slug EXTRA_DS=a,b [SCORE_AFTER=1] .venv/bin/python proto/r14_resynth/make_driver2.py ACC SEED HOURS"""
import sys, os, json, ast
acc, seed, hours = sys.argv[1], sys.argv[2], sys.argv[3]
HERE = os.path.dirname(os.path.abspath(__file__))
inner = open(f"{HERE}/train_resynth.py").read(); head = "import os, sys, math, time, json, random, subprocess, zipfile"; assert head in inner
srcs = []
for k in (0, 1):
    env = {"SEED": seed, "HOURS": hours, "RUN": f"flow_seed{seed}", **{a: str(b) for a, b in json.loads(os.environ[f"ENV{k}"]).items()},
           "OUT_DIR": f"/kaggle/working/cfg{k}", "TMP_DIR": f"/kaggle/temp/cfg{k}"}
    s = inner.replace(head, head + "\nos.environ.update(" + repr(env) + ")", 1); ast.parse(s); srcs.append(s)
drv = f'''"""EyeLock R14 resynth: two configs, one per GPU, crash-proof chunk loops."""
import os, subprocess, sys, threading
SRC = {srcs!r}
def run(k):
    p = f"/kaggle/temp_inner{{k}}.py"; open(p, "w").write(SRC[k]); d = f"/kaggle/temp/cfg{{k}}"; os.makedirs(d, exist_ok=True); fails = 0
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k))
    for attempt in range(40):
        if os.path.exists(d + "/DONE"): break
        r = subprocess.run([sys.executable, p], env=env); print(f"[driver cfg{{k}}] chunk {{attempt}} exit {{r.returncode}}", flush=True)
        if os.path.exists(d + "/DONE"): break
        fails = 0 if r.returncode in (3, -9, 137) else fails + 1
        if fails >= 3: print(f"[driver cfg{{k}}] 3 crashes in a row -> stop", flush=True); break
T = [threading.Thread(target=run, args=(k,)) for k in (0, 1)]; [t.start() for t in T]; [t.join() for t in T]
print("[driver] finished", flush=True)
'''
if os.environ.get("SCORE_AFTER", "0") == "1":   # opt-in in-kernel scoring (proto/score_after.py); needs eyelock-eval-bundle in EXTRA_DS
    sys.path.insert(0, os.path.dirname(HERE)); import score_after as _SA
    drv += _SA.driver_block(os.path.dirname(os.path.dirname(HERE)), [json.loads(os.environ[f"ENV{k}"]) for k in (0, 1)])
ast.parse(drv)
u = os.environ["KUSER"]; SL = os.environ["KSLUG"]; d = f"{HERE}/kaggle_acc{acc}"; os.makedirs(d, exist_ok=True)
open(f"{d}/train_flow_driver.py", "w").write(drv)
ds = [f"{u}/{x}" for x in (["eyelock-gazenet"] + [x for x in os.environ.get("EXTRA_DS", "").split(",") if x])]
json.dump(dict(id=f"{u}/{SL}", title=SL, code_file="train_flow_driver.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
               enable_internet=True, dataset_sources=ds, competition_sources=[], kernel_sources=[]), open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d, "datasets", ds)

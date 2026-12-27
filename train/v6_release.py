"""Hold round-6 evaluation until the extra acc2 run (r6x) is fully downloaded and the moved acc3 job (on acc2) has finished,
then release the hold and restart the orchestrator (it downloads acc3's checkpoint itself and evaluates all candidates)."""
import sys, os, time, subprocess, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = ["x"]
import orchestrator as O, torch
env = dict(os.environ, KAGGLE_API_TOKEN=O.tok(2)); LOG = f"{O.R}/logs/r6x.log"
def log(m): open(LOG, "a").write(time.strftime("%m-%d %H:%M ") + "[release] " + m + "\n")
def ok_ckpt(d):
    if glob.glob(f"{d}/*.kaggle-partial"): return False
    try: return all(torch.load(f, map_location="cpu", weights_only=False).get("encoder") is not None for f in glob.glob(f"{d}/*_best.pt")) and bool(glob.glob(f"{d}/*_best.pt"))
    except Exception: return False
while True:
    s = subprocess.run([O.KG, "kernels", "status", "KUSER2/eyelock-r6-train-m"], env=env, capture_output=True, text=True, timeout=120).stdout
    if ok_ckpt(f"{O.R}/train/outputs/mf6_acc2x") and any(k in s for k in ("COMPLETE", "ERROR", "CANCEL")): break
    time.sleep(300)
log("r6x checkpoint OK + moved acc3 job " + s.strip()[-30:] + " -> releasing round-6 evaluation")
os.remove(f"{O.R}/logs/.v6_hold")
subprocess.Popen(["caffeinate", "-i", O.PY, f"{O.R}/train/orchestrator.py", "--v6"], stdout=open(f"{O.R}/logs/orch_v6_stdout.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)

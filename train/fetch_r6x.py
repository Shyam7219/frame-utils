"""Wait for the extra acc2 run (eyelock-r6x-train) and drop its checkpoint where the round-6 evaluation looks."""
import sys, os, time, subprocess, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = ["x"]
import orchestrator as O
env = dict(os.environ, KAGGLE_API_TOKEN=O.tok(2)); D = f"{O.R}/train/outputs/mf6_acc2x"; LOG = f"{O.R}/logs/r6x.log"
def log(m): open(LOG, "a").write(time.strftime("%m-%d %H:%M ") + m + "\n")
log("waiting for KUSER2/eyelock-r6x-train")
while True:
    try: s = subprocess.run([O.KG, "kernels", "status", "KUSER2/eyelock-r6x-train"], env=env, capture_output=True, text=True, timeout=120).stdout
    except Exception: s = ""
    if any(k in s for k in ("COMPLETE", "ERROR", "CANCEL")): break
    time.sleep(300)
log("status " + s.strip()[-40:]); os.makedirs(D, exist_ok=True)
for _ in range(5):
    subprocess.run([O.KG, "kernels", "output", "KUSER2/eyelock-r6x-train", "-p", D, "--file-pattern", r"(_best\.pt|\.log|_log\.json)$"], env=env, capture_output=True, timeout=7200)
    if glob.glob(f"{D}/*_best.pt"): break
    time.sleep(120)
log("files " + str(sorted(os.listdir(D))) + (" | v6 already evaluated -> run manually" if os.path.exists(O.R + "/logs/.orch_v6_done") else ""))

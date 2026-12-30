"""Autopilot (GitHub Actions, zero Claude tokens): keeps GPUs busy when the brain is silent
(e.g. Claude usage limit reached). Runs after watch.py.

The brain pre-queues launch jobs in cloud/queue/<name>.sh, each with cloud/queue/<name>.gate.json
(the 9-role gate dict, written and reviewed by the brain at queue time). Header lines in the .sh:
  # ACC: 3                       Kaggle account the job launches on
  # SLOTS: 2                     GPU sessions it needs on that account (default 2)
  # WATCH: KUSER3/eyelock-x      kernel slug(s) to add to state.watch (repeatable)
If GPU slots have been idle >= IDLE_MIN minutes (brain did not fill them), the oldest queued job
whose account has enough free slots is moved to cloud/jobs/, its gate is installed as state.gate /
state.gate_job (so cloud/gate_check.py still enforces 9/9), and kaggle-run is dispatched.
At most one launch per account per run. Never invents jobs: an empty queue launches nothing.
Prints LAUNCHED <name> lines; exit 0 always.
"""
import glob, json, os, re, shutil, time

D = os.path.dirname(os.path.abspath(__file__))
IDLE_MIN = int(os.environ.get("AUTOPILOT_IDLE_MIN", "60"))
st_p, ls_p = f"{D}/state.json", f"{D}/last_status.json"
st = json.load(open(st_p)); last = json.load(open(ls_p)) if os.path.exists(ls_p) else {}

idle_since = last.get("_idle_since")
if not idle_since or time.time() - idle_since < IDLE_MIN * 60:
    print("autopilot: not idle long enough", idle_since); raise SystemExit(0)

act = {n: 0 for n in (1, 2, 3, 4)}
for k, s in last.items():
    if not k.startswith("_") and s in ("QUEUED", "RUNNING"): act[int(k.split("/")[0])] += 1

launched, used = [], set()
for sh in sorted(glob.glob(f"{D}/queue/*.sh"), key=os.path.getmtime):
    name = os.path.basename(sh)[:-3]; txt = open(sh).read()
    m = re.search(r"^# ACC:\s*(\d)", txt, re.M)
    if not m: print("autopilot: skip (no # ACC):", name); continue
    acc = int(m.group(1)); slots = int((re.search(r"^# SLOTS:\s*(\d)", txt, re.M) or [0, 2])[1])
    gp = f"{D}/queue/{name}.gate.json"
    if acc in {int(x) for x in st.get("quota_out", [])}: continue
    if acc in used or 2 - act[acc] < slots or not os.path.exists(gp): continue
    if os.path.exists(f"{D}/jobs/{name}.sh"): print("autopilot: skip (exists in jobs):", name); continue
    st["gate"] = json.load(open(gp)); st["gate_job"] = name
    for w in re.findall(r"^# WATCH:\s*(\S+)", txt, re.M):
        if w not in st.setdefault("watch", []): st["watch"].append(w)
    shutil.move(sh, f"{D}/jobs/{name}.sh"); os.remove(gp)
    st.setdefault("notes", []).append(time.strftime("%d %b %H:%M UTC", time.gmtime()) +
                                      f" AUTOPILOT launched queued job {name} on acc{acc} (brain silent, slots idle)")
    act[acc] += slots; used.add(acc); launched.append(name)
    break  # one job per run: kaggle-run gate_check reads a single state.gate_job

if launched:
    json.dump(st, open(st_p, "w"), indent=1)
    with open(f"{D}/WAKE", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M UTC ", time.gmtime()) + "AUTOPILOT launched " + ", ".join(launched) + "\n")
for n in launched: print("LAUNCHED", n)

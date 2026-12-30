"""Cheap Kaggle watcher (GitHub Actions, zero Claude tokens).
Reads cloud/state.json "watch" = [[acc, slug], ...]; if any kernel's status changed
since cloud/last_status.json, appends a line to cloud/WAKE (reason) so the cloud brain does real work.
"""
import json, os, re, subprocess, time

USERS = {n: os.environ.get(f"KAGGLE_{n}_USER", "") for n in (1, 2, 3, 4)}
D = os.path.dirname(os.path.abspath(__file__))


def status(n, slug):
    tok = os.environ.get(f"KAGGLE_{n}_KEY")
    if not tok: return "NOKEY"
    for _ in range(3):
        try:
            r = subprocess.run(["kaggle", "kernels", "status", f"{USERS[n]}/{slug}"], capture_output=True, text=True,
                               timeout=90, env=dict(os.environ, KAGGLE_API_TOKEN=tok))
            m = re.search(r"QUEUED|RUNNING|COMPLETE|ERROR|CANCEL\w*", r.stdout + r.stderr)
            if m: return m.group(0)
        except Exception: pass
        time.sleep(10)
    return "UNKNOWN"


st = json.load(open(f"{D}/state.json"))
lp = f"{D}/last_status.json"
last = json.load(open(lp)) if os.path.exists(lp) else {}
cur, changes = {}, []
def _pair(w):   # accepts [2, "slug"], "2/slug", "KUSER2/slug"
    import re as _re
    if not isinstance(w, str): return int(w[0]), w[1]
    a, b = w.split("/", 1); return int(_re.sub(r"\D", "", a)), b
for n, slug in map(_pair, st.get("watch", [])):
    k = f"{n}/{slug}"; s = status(n, slug)
    if s == "UNKNOWN": s = last.get(k, "UNKNOWN")  # network blip: keep old value, never wake for it
    cur[k] = s
    if last.get(k) != s and s not in ("UNKNOWN", "NOKEY"): changes.append(f"{k}: {last.get(k)} -> {s}")
due = bool(st.get("wake_at")) and time.strftime("%Y-%m-%dT%H:%M", time.gmtime()) >= st["wake_at"] and last.get("_due") != st["wake_at"]
if due: cur["_due"] = st["wake_at"]
elif "_due" in last: cur["_due"] = last["_due"]
# IDLE HEARTBEAT: free GPU slots (2 per account) wake the brain every 40 min until filled
act = {n: 0 for n in (1, 2, 3, 4)}
for k, s in cur.items():
    if not k.startswith("_") and s in ("QUEUED", "RUNNING"): act[int(k.split("/")[0])] += 1
qo = {int(x) for x in st.get("quota_out", [])}  # accounts whose weekly GPU quota is used up: not "free"
free = sum(max(0, 2 - a) for n, a in act.items() if n not in qo); now = time.time()
cur["_idle_since"] = (last.get("_idle_since") or now) if free else None
cur["_idle_wake"] = last.get("_idle_wake", 0)
idle = free > 0 and now - cur["_idle_wake"] >= 2400
if idle:
    cur["_idle_wake"] = now; mins = int((now - cur["_idle_since"]) / 60)
    changes.append(f"IDLE HEARTBEAT: {free}/8 GPU slots free for {mins} min (per-acc active {act}) - launch top next_action now" + ("; IDLE >90 min: email Shyam the blocker" if mins >= 90 else ""))
json.dump(cur, open(lp, "w"), indent=1)
if changes or due:
    with open(f"{D}/WAKE", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M UTC ", time.gmtime()) + ("; ".join(changes) or "wake_at reached") + "\n")
print(cur, changes, "due" if due else "")

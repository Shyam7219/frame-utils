"""Mechanical 9-role gate (runs in GitHub Actions before any Kaggle launch job).
Usage: python cloud/gate_check.py <job_name>   -> exit 0 = pass, 1 = fail (reason printed)."""
import json, re, sys
ROLES = ["mathematician", "architect", "trainer", "ai scientist", "data scientist", "ai engineer", "ml engineer", "researcher", "scientist"]
job = sys.argv[1]; st = json.load(open("cloud/state.json")); g = st.get("gate") or {}
errs = []
if st.get("gate_job") != job: errs.append(f'state.gate_job must equal "{job}" (gate written for THIS launch), got {st.get("gate_job")!r}')
keys = {k.lower(): v for k, v in g.items()}
def find(r):  # 'scientist' must not match 'ai scientist'/'data scientist'
    c = [k for k in keys if (k == r if r == "scientist" else r in k)]; return keys[c[0]] if c else None
seen = {}
for r in ROLES:
    v = find(r)
    if not v: errs.append(f"missing role: {r}"); continue
    v = str(v)
    if not v.upper().startswith("PASS"): errs.append(f"{r}: not PASS -> {v[:80]}")
    if len(v) < 40: errs.append(f"{r}: too short, give evidence")
    if not re.search(r"\d", v): errs.append(f"{r}: no number/evidence")
    norm = re.sub(r"\W+", " ", v.lower()).strip()
    if norm in seen: errs.append(f"{r}: identical to {seen[norm]} (copy-paste)")
    seen[norm] = r
if errs: print("GATE FAIL:\n- " + "\n- ".join(errs)); sys.exit(1)
print("GATE PASS 9/9")

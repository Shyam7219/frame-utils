# Run the kaggle CLI as account N (same token mechanism as train/orchestrator.py; tokens are never printed).
# usage: .venv/bin/python train/kaggle_gg_smoke/kg.py 4 kernels status "{U}/eyelock-gg-smoke"   ({U} = that account's username)
import os, subprocess, sys
R = "/Users/prathameshphadtare/Projects/job-search-toolkit/eyelock"
def tok(n): return next(l.split("=", 1)[1].strip() for l in open(f"{R}/.env") if l.startswith(f"KAGGLE_{n}_KEY="))
def user(n): return open(f"{R}/.kaggle_user{n}").read().strip()
n = int(sys.argv[1]); args = [a.replace("{U}", user(n)) for a in sys.argv[2:]]
r = subprocess.run([f"{R}/.venv/bin/kaggle", *args], env=dict(os.environ, KAGGLE_API_TOKEN=tok(n)), capture_output=True, text=True, timeout=1800)
print((r.stdout + r.stderr)[-3000:])

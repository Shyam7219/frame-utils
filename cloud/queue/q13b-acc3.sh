# ACC: 3
# SLOTS: 1
# WATCH: KUSER3/eyelock-resynth-q13b
set +e
exec </dev/null
python3 - <<'P' > $OUT/gen.txt 2>&1
import ast, re, json, os, subprocess
s = open("proto/r14_resynth/kaggle_acc2/train_flow_driver.py").read()
src = [ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n, ast.Assign) and n.targets[0].id == "SRC"][0]
base = ast.literal_eval(re.findall(r"os.environ.update\((\{.*?\})\)", src[0], re.S)[0])
for k in ("SEED", "RUN", "OUT_DIR", "TMP_DIR", "HOURS"): base.pop(k)
ex = "eyelock-eott,eyelock-lppairs,eyelock-cgpairs,eyelock-columbia,eyelock-saccadejs,eyelock-eval-cx8,eyelock-eval-bundle"
env = dict(os.environ, SCORE_AFTER="1", ENV0=json.dumps({**base, "W_ADV":"0.05","W_GRAIN":"0.5"}), ENV1=json.dumps({**base, "W_ADV":"0.05","W_GRAIN":"0.5","SJ_P":"0.4"}), KUSER="KUSER3", KSLUG="eyelock-resynth-q13b", EXTRA_DS=ex)
r = subprocess.run(["python3", "proto/r14_resynth/make_driver2.py", "3", "52", "1"], env=env, capture_output=True, text=True); print(r.stdout, r.stderr[-500:])
P
kg 3 kernels push -p proto/r14_resynth/kaggle_acc3 > $OUT/push.txt 2>&1
exit 0

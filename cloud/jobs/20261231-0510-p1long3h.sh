# ACC: 2
# SLOTS: 1
# WATCH: KUSER2/eyelock-resynth-p1long3h
set +e
exec </dev/null
python3 - <<'P' > $OUT/gen.txt 2>&1
import ast, re, json, os, subprocess
s = open("proto/r14_resynth/kaggle_acc2/train_flow_driver.py").read()
src = [ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n, ast.Assign) and n.targets[0].id == "SRC"][0]
base = ast.literal_eval(re.findall(r"os.environ.update\((\{.*?\})\)", src[0], re.S)[0])
for k in ("SEED", "RUN", "OUT_DIR", "TMP_DIR", "HOURS"): base.pop(k)
p1 = {"INIT_CKPT":"flow_v9b0_best.pt","D_MATCH":"1","D_ARCH":"resnet34","MEET_P":"0.7","ADV_START":"300","ADV_RAMP":"700","D_START":"0","R1_GAMMA":"1","D_LR":"1e-4","SCORE_IDENT":"1"}
ex = "eyelock-eval-bundle,eyelock-columbia,eyelock-eott,eyelock-eval-cx9"
env = dict(os.environ, SCORE_AFTER="1", ENV0=json.dumps({**base, **p1, "W_ADV":"0.02"}), ENV1=json.dumps({**base, **p1, "W_ADV":"0.02","D_LR":"5e-5"}), KUSER="KUSER2", KSLUG="eyelock-resynth-p1long3h", EXTRA_DS=ex)
r = subprocess.run(["python3", "proto/r14_resynth/make_driver2.py", "2", "62", "3"], env=env, capture_output=True, text=True); print(r.stdout, r.stderr[-500:])
P
grep -c D_MATCH proto/r14_resynth/kaggle_acc2/train_flow_driver.py > $OUT/dmatch_count.txt
kg 2 kernels push -p proto/r14_resynth/kaggle_acc2 > $OUT/push.txt 2>&1
exit 0

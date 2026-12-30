set +e
exec </dev/null
# acc3: copy saccadejs (from acc1) + v10a0 best ckpt as dataset
D=/tmp/c_sj; rm -rf $D; mkdir -p $D
kg 1 datasets download KUSER1/eyelock-saccadejs -p $D --unzip > $OUT/dl_sj.txt 2>&1
du -sh $D > $OUT/sj_size.txt
echo '{"title":"eyelock-saccadejs","id":"KUSER3/eyelock-saccadejs","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 3 datasets create -p $D --dir-mode zip > $OUT/cr_sj.txt 2>&1
C=/tmp/c_ck; rm -rf $C /tmp/o2v10a; mkdir -p $C /tmp/o2v10a
kg 2 kernels output KUSER2/eyelock-resynth-v10a -p /tmp/o2v10a > $OUT/dl_ck.txt 2>&1
cp /tmp/o2v10a/cfg0/flow_seed9_best.pt $C/v10a0_best.pt; ls -la $C > $OUT/ck.txt
echo '{"title":"eyelock-v10ckpt","id":"KUSER3/eyelock-v10ckpt","licenses":[{"name":"CC0-1.0"}]}' > $C/dataset-metadata.json
kg 3 datasets create -p $C > $OUT/cr_ck.txt 2>&1
for i in $(seq 1 30); do sleep 15; kg 3 datasets status KUSER3/eyelock-saccadejs > $OUT/st_sj.txt 2>&1; kg 3 datasets status KUSER3/eyelock-v10ckpt > $OUT/st_ck.txt 2>&1; grep -qi ready $OUT/st_sj.txt && grep -qi ready $OUT/st_ck.txt && break; done
python3 - <<'P' > $OUT/gen.txt 2>&1
import ast, re, json, os, subprocess
s = open("proto/r14_resynth/kaggle_acc2/train_flow_driver.py").read()
src = [ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n, ast.Assign) and n.targets[0].id == "SRC"][0]
base = ast.literal_eval(re.findall(r"os.environ.update\((\{.*?\})\)", src[0], re.S)[0])
for k in ("SEED", "RUN", "OUT_DIR", "TMP_DIR", "HOURS"): base.pop(k)
ex = "eyelock-eott,eyelock-lppairs,eyelock-cgpairs,eyelock-columbia,eyelock-saccadejs,eyelock-eval-cx8,eyelock-eval-bundle"
def mk(a, seed, hours, slug, e0, e1, extra=""):
    env = dict(os.environ, SCORE_AFTER="1", ENV0=json.dumps({**base, **e0}), ENV1=json.dumps({**base, **e1}), KUSER=f"KUSER{a}", KSLUG=slug, EXTRA_DS=ex + extra)
    r = subprocess.run(["python3", "proto/r14_resynth/make_driver2.py", str(a), str(seed), str(hours)], env=env, capture_output=True, text=True); print(r.stdout, r.stderr[-500:])
a0 = {"W_ADV": "0.05", "W_GRAIN": "0.5"}
# acc3: long continuation of v10a0 (cfg0 same LR, cfg1 half LR)
mk(3, 41, 5, "eyelock-resynth-v12a", {**a0, "INIT_CKPT": "v10a0_best.pt"}, {**a0, "INIT_CKPT": "v10a0_best.pt", "LR": "2.5e-4"}, ",eyelock-v10ckpt")
# acc4 + acc1: replicate v10a0 recipe, new seeds, 1h
mk(4, 31, 1, "eyelock-resynth-v12b", a0, {"W_ADV": "0.05", "W_GRAIN": "0.5", "SJ_P": "0.4"})
mk(1, 32, 1, "eyelock-resynth-v12c", a0, {"W_ADV": "0.1", "W_GRAIN": "0.5"})
P
for a in 3 4 1; do kg $a kernels push -p proto/r14_resynth/kaggle_acc$a > $OUT/push$a.txt 2>&1; done
sleep 30
kg 3 kernels status KUSER3/eyelock-resynth-v12a >> $OUT/push3.txt 2>&1
kg 4 kernels status KUSER4/eyelock-resynth-v12b >> $OUT/push4.txt 2>&1
kg 1 kernels status KUSER1/eyelock-resynth-v12c >> $OUT/push1.txt 2>&1
exit 0

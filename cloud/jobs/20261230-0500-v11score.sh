set +e
exec </dev/null
# v11 1h ablations with IN-KERNEL scoring (SCORE_AFTER=1) on acc1 + acc4. copy eval-bundle acc3 -> acc1,acc4 first.
D=/tmp/c_eb; rm -rf $D; mkdir -p $D
kg 3 datasets download KUSER3/eyelock-eval-bundle -p $D --unzip > $OUT/dl.txt 2>&1
du -sh $D > $OUT/size.txt
for a in 1 4; do
  echo "{\"title\":\"eyelock-eval-bundle\",\"id\":\"KUSER$a/eyelock-eval-bundle\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > $D/dataset-metadata.json
  kg $a datasets create -p $D --dir-mode zip > $OUT/cr$a.txt 2>&1
done
for a in 1 4; do for i in $(seq 1 30); do sleep 15; kg $a datasets status KUSER$a/eyelock-eval-bundle > $OUT/st$a.txt 2>&1; grep -qi ready $OUT/st$a.txt && break; done; done
python3 - <<'P' > $OUT/gen.txt 2>&1
import ast, re, json, os, subprocess
s = open("proto/r14_resynth/kaggle_acc2/train_flow_driver.py").read()
src = [ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n, ast.Assign) and n.targets[0].id == "SRC"][0]
base = ast.literal_eval(re.findall(r"os.environ.update\((\{.*?\})\)", src[0], re.S)[0])
for k in ("SEED", "RUN", "OUT_DIR", "TMP_DIR", "HOURS"): base.pop(k)
ex = "eyelock-eott,eyelock-lppairs,eyelock-cgpairs,eyelock-columbia,eyelock-saccadejs,eyelock-eval-cx8,eyelock-eval-bundle"
def mk(a, seed, e0, e1):
    env = dict(os.environ, SCORE_AFTER="1", ENV0=json.dumps({**base, **e0}), ENV1=json.dumps({**base, **e1}), KUSER=f"KUSER{a}", KSLUG=f"eyelock-resynth-v11{'a' if a==1 else 'b'}", EXTRA_DS=ex)
    print(subprocess.run(["python3", "proto/r14_resynth/make_driver2.py", str(a), str(seed), "1"], env=env, capture_output=True, text=True))
mk(1, 21, {"W_ADV": "0.1", "W_GRAIN": "1.0"}, {"W_ADV": "0.05", "W_GRAIN": "2.0"})
mk(4, 22, {"W_ADV": "0.05", "W_GRAIN": "1.0"}, {"W_ADV": "0.1", "W_GRAIN": "2.0"})
P
for a in 1 4; do kg $a kernels push -p proto/r14_resynth/kaggle_acc$a > $OUT/push$a.txt 2>&1; done
sleep 30
kg 1 kernels status KUSER1/eyelock-resynth-v11a >> $OUT/push1.txt 2>&1
kg 4 kernels status KUSER4/eyelock-resynth-v11b >> $OUT/push4.txt 2>&1
exit 0

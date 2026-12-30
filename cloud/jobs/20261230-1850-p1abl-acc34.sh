# ACC: 3
# SLOTS: 2
# WATCH: KUSER3/eyelock-resynth-p1abl3
set +e
exec </dev/null
# 1) copy datasets acc2 -> acc3/acc4 if missing (cx9 + eval-bundle/columbia/eott)
for d in eyelock-eval-cx9 eyelock-eval-bundle eyelock-columbia eyelock-eott; do
  D=/tmp/cp_$d; rm -rf $D; mkdir -p $D; got=0
  for src in 2 3 4 1; do
    kg $src datasets download KUSER$src/$d -p $D --unzip > $OUT/dl_$d.txt 2>&1 && [ "$(ls $D | wc -l)" -gt 0 ] && got=$src && break
  done
  echo "$d from acc$got" >> $OUT/copy.txt
  for a in 3 4; do
    [ "$a" = "$got" ] && continue
    kg $a datasets status KUSER$a/$d > $OUT/st_${d}_$a.txt 2>&1
    if ! grep -qi ready $OUT/st_${d}_$a.txt; then
      echo "{\"title\":\"$d\",\"id\":\"KUSER$a/$d\",\"licenses\":[{\"name\":\"other\"}]}" > $D/dataset-metadata.json
      kg $a datasets create -p $D --dir-mode zip > $OUT/create_${d}_$a.txt 2>&1
    fi
  done
done
for a in 3 4; do for d in eyelock-eval-cx9 eyelock-eval-bundle eyelock-columbia eyelock-eott; do
  for i in $(seq 1 30); do kg $a datasets status KUSER$a/$d > $OUT/s.txt 2>&1; grep -qi ready $OUT/s.txt && break; sleep 20; done
  echo "acc$a $d: $(cat $OUT/s.txt | head -1)" >> $OUT/ready.txt
done; done
# 2) generate + push 1h ablations (D_MATCH detector-in-loop), same code as the smoked p1abl1h
cat > /tmp/gen.py <<'P'
import ast, re, json, os, subprocess, sys
acc, slug, seed, w0, w1, m0, m1 = sys.argv[1:8]
s = open("proto/r14_resynth/kaggle_acc2/train_flow_driver.py").read()
src = [ast.literal_eval(n.value) for n in ast.parse(s).body if isinstance(n, ast.Assign) and n.targets[0].id == "SRC"][0]
base = ast.literal_eval(re.findall(r"os.environ.update\((\{.*?\})\)", src[0], re.S)[0])
for k in ("SEED", "RUN", "OUT_DIR", "TMP_DIR", "HOURS", "W_ADV", "MEET_P"): base.pop(k, None)
p1 = {"INIT_CKPT":"flow_v9b0_best.pt","D_MATCH":"1","D_ARCH":"resnet34","ADV_START":"300","ADV_RAMP":"700","D_START":"0","R1_GAMMA":"1","D_LR":"1e-4","SCORE_IDENT":"1"}
ex = "eyelock-eval-bundle,eyelock-columbia,eyelock-eott,eyelock-eval-cx9"
env = dict(os.environ, SCORE_AFTER="1", ENV0=json.dumps({**base, **p1, "W_ADV":w0, "MEET_P":m0}), ENV1=json.dumps({**base, **p1, "W_ADV":w1, "MEET_P":m1}), KUSER="KUSER"+acc, KSLUG=slug, EXTRA_DS=ex)
r = subprocess.run(["python3", "proto/r14_resynth/make_driver2.py", acc, seed, "1"], env=env, capture_output=True, text=True); print(r.stdout, r.stderr[-500:])
P
python3 /tmp/gen.py 3 eyelock-resynth-p1abl3 63 0.1 0.02 0.7 0.3 > $OUT/gen3.txt 2>&1
python3 /tmp/gen.py 4 eyelock-resynth-p1abl4 64 0.05 0.05 0.3 1.0 > $OUT/gen4.txt 2>&1
kg 3 kernels push -p proto/r14_resynth/kaggle_acc3 > $OUT/push3.txt 2>&1
kg 4 kernels push -p proto/r14_resynth/kaggle_acc4 > $OUT/push4.txt 2>&1
exit 0

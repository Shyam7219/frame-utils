set +e
exec </dev/null
# copy eyelock-eval-cx8 (holds INIT ckpt flow_v8b0_best.pt + cx pairs) acc2 -> acc1,acc4; push v10b (acc4) and v10c (acc1) 1h resynth ablations
D=/tmp/c_cx8; rm -rf $D; mkdir -p $D
kg 2 datasets download KUSER2/eyelock-eval-cx8 -p $D --unzip > $OUT/dl.txt 2>&1
du -sh $D > $OUT/size.txt; ls $D | head -20 >> $OUT/size.txt
for a in 1 4; do
  echo "{\"title\":\"eyelock-eval-cx8\",\"id\":\"KUSER$a/eyelock-eval-cx8\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > $D/dataset-metadata.json
  kg $a datasets create -p $D --dir-mode zip > $OUT/cr$a.txt 2>&1
done
for a in 1 4; do for i in $(seq 1 30); do sleep 15; kg $a datasets status KUSER$a/eyelock-eval-cx8 > $OUT/st$a.txt 2>&1; grep -qi ready $OUT/st$a.txt && break; done; done
python3 - <<'P'
import shutil, re, json, os
def mk(a, slug, seed, e0, e1):
    src = "proto/r14_resynth/kaggle_acc2"; dst = f"proto/r14_resynth/kaggle_acc{a}"
    s = open(f"{src}/train_flow_driver.py").read()
    parts = s.split("os.environ.update(")
    assert len(parts) == 3
    def patch(chunk, e):
        for k, v in e.items():
            chunk, n = re.subn(r"\\'%s\\': \\'[^\\]*\\'" % k, "\\\\'%s\\\\': \\\\'%s\\\\'" % (k, v), chunk, count=1); assert n == 1, k
        return chunk
    s2 = parts[0] + "os.environ.update(" + patch(parts[1], e0) + "os.environ.update(" + patch(parts[2], e1)
    s2 = s2.replace("\\'SEED\\': \\'9\\'", "\\'SEED\\': \\'%d\\'" % seed).replace("flow_seed9", "flow_seed%d" % seed)
    os.makedirs(dst, exist_ok=True); open(f"{dst}/train_flow_driver.py", "w").write(s2)
    m = json.load(open(f"{src}/kernel-metadata.json")); m["id"] = f"KUSER{a}/{slug}"; m["title"] = slug
    m["dataset_sources"] = [d.replace("KUSER2", f"KUSER{a}") for d in m["dataset_sources"]]
    json.dump(m, open(f"{dst}/kernel-metadata.json", "w"), indent=1)
mk(4, "eyelock-resynth-v10b", 10, {"W_ADV": "0.05", "W_GRAIN": "2.0"}, {"W_ADV": "0", "W_GRAIN": "4.0"})
mk(1, "eyelock-resynth-v10c", 11, {"W_ADV": "0.05", "W_GRAIN": "1.0"}, {"W_ADV": "0.1", "W_GRAIN": "1.0"})
P
for a in 4 1; do kg $a kernels push -p proto/r14_resynth/kaggle_acc$a > $OUT/push$a.txt 2>&1; done
sleep 30
kg 4 kernels status KUSER4/eyelock-resynth-v10b >> $OUT/push4.txt 2>&1
kg 1 kernels status KUSER1/eyelock-resynth-v10c >> $OUT/push1.txt 2>&1
exit 0

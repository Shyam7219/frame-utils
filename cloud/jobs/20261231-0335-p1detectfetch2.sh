# fetch p1 detect result acc2
D=$OUT/det; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-detect -p $D >/dev/null 2>&1
ls $D | head
cp $D/detect.json $OUT/ 2>/dev/null
python3 - <<'PY'
import json,os
p=os.environ['OUT']+'/det/detect.json'
d=json.load(open(p))
print(json.dumps(d)[:3500])
PY

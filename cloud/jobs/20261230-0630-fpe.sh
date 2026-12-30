set +e
exec </dev/null
mkdir -p $OUT/d
kg 2 kernels output KUSER2/eyelock-detect -p $OUT/d > /dev/null 2>&1
python3 - <<'PY' > $OUT/fpe.txt
import json,os,glob
f=glob.glob(os.environ['OUT']+'/d/*.log')[0]
t=json.load(open(f)); s=''.join(x['data'] for x in t)
i=s.find('Fatal Python')
print(len(s), i); print(s[max(0,i-1500):i+2500] if i>=0 else s[-1500:])
PY
exit 0

n=eyelock-detect; mkdir -p /tmp/o/$n
for a in "1 KUSER1" "2 KUSER2" "3 KUSER3" "4 KUSER4"; do set -- $a; kg $1 kernels list --mine --page-size 6 2>&1 | head -8 | cut -c1-160; done
kg 2 kernels status KUSER2/$n
kg 2 kernels output KUSER2/$n -p /tmp/o/$n >/dev/null 2>&1 || true
python3 - <<'P' > $OUT/detect_err.txt
import json,glob
for f in glob.glob('/tmp/o/eyelock-detect/*.log'):
    ev=json.load(open(f)); 
    print(len(ev), ev[0].get('time'), ev[-1].get('time'))
    txt=''.join(e['data'] for e in ev)
    i=txt.find('Fatal Python'); print(txt[max(0,i-1500):i+300] if i>=0 else txt[-1500:])
    print('first lines:', txt[:300])
P
cp /tmp/o/$n/detect.json $OUT/ 2>/dev/null || true

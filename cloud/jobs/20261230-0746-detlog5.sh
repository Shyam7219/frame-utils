set +e
exec </dev/null
D=/tmp/odet; rm -rf $D; mkdir -p $D
kg 2 kernels output KUSER2/eyelock-detect -p $D > $OUT/dl.txt 2>&1
python3 - > $OUT/stack.txt 2>&1 <<'PY'
import re
t=open('/tmp/odet/eyelock-detect.log').read()
i=t.find('Current thread')
s=t[max(i,0):max(i,0)+3500] if i>=0 else t[-3000:].replace('\\n','\n').replace('\\"','"')
print(re.sub(r'Extension modules.*','',s,flags=re.S))
PY
exit 0

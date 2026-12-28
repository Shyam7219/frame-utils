set +e
exec </dev/null
K=proto/kaggle_eval/kernel_diag
cp $K/diag.py $K/diag_body.py
python3 - <<'PY'
import repr as _r
PY
python3 - <<'PY'
K="proto/kaggle_eval/kernel_diag/"
src=open("proto/kaggle_eval/kernel_detect/detect.py").read()
body=open(K+"diag_body.py").read()
hdr="import types,sys\nD0=types.ModuleType('detect'); D0.__file__='detect.py'\nexec(compile("+repr(src)+",'detect.py','exec'),D0.__dict__); sys.modules['detect']=D0\n"
open(K+"diag.py","w").write(hdr+body)
PY
rm $K/diag_body.py $K/detect.py
python3 -c "import ast;ast.parse(open('$K/diag.py').read())" >> $OUT/syntax.txt 2>&1
kg 2 kernels push -p $K >> $OUT/push.txt 2>&1
kg 2 kernels status KUSER2/eyelock-diag >> $OUT/st.txt 2>&1
exit 0

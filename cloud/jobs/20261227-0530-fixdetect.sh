# update eyelock-eval-code (acc2) with the numpy-noise train_flow.py, relaunch detect with v3 candidates
D=/tmp/code; mkdir -p $D
kg 2 datasets download KUSER2/eyelock-eval-code -p $D --unzip
ls $D | head
cp proto/r13_flow/train_flow.py $D/train_flow.py
[ -e $D/dataset-metadata.json ] || echo '{"title":"eyelock-eval-code","id":"KUSER2/eyelock-eval-code","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
cat $D/dataset-metadata.json
kg 2 datasets version -p $D -m "numpy noise (SIGFPE fix)" --dir-mode skip
sleep 40
kg 2 kernels push -p proto/kaggle_eval/kernel_detect
kg 2 kernels status KUSER2/eyelock-detect

# detect rerun: v26 SIGFPE persisted on cuda randn (line 106): numpy noise on all devices; refresh eval-code, rerun detect (acc2)
D=/tmp/code; mkdir -p $D
kg 2 datasets download KUSER2/eyelock-eval-code -p $D --unzip
cp proto/r13_flow/train_flow.py proto/r14_resynth/train_resynth.py bench/unified/adapters.py $D/
[ -e $D/dataset-metadata.json ] || echo '{"title":"eyelock-eval-code","id":"KUSER2/eyelock-eval-code","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 2 datasets version -p $D -m "numpy noise all devices" --dir-mode skip
sleep 40
kg 2 kernels push -p proto/kaggle_eval/kernel_detect
kg 2 kernels status KUSER2/eyelock-detect

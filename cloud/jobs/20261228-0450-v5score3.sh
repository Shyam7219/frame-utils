set +e
exec </dev/null
D=/tmp/cx5; mkdir -p $D
for p in "a 1 eyelock-flow-v5a" "b 3 eyelock-flow-v5b" "c 4 eyelock-flow-v5c"; do
 set -- $p; o=/tmp/o$2; rm -rf $o; mkdir -p $o
 kg $2 kernels output KUSER$2/$3 -p $o > $OUT/dl$2.txt 2>&1
 for k in 0 1; do f=$(ls $o/cfg$k/flow_seed*_best.pt 2>/dev/null | head -1); [ -n "$f" ] && cp $f $D/flow_v5$1${k}_best.pt; done
 ls $o >> $OUT/dl$2.txt
done
ls -l $D > $OUT/cx5_files.txt
echo '{"title":"eyelock-eval-cx5","id":"KUSER2/eyelock-eval-cx5","licenses":[{"name":"CC0-1.0"}]}' > $D/dataset-metadata.json
kg 2 datasets create -p $D --dir-mode skip > $OUT/ds_create.txt 2>&1 || kg 2 datasets version -p $D -m v5 --dir-mode skip >> $OUT/ds_create.txt 2>&1
exit 0

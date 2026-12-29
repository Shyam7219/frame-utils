set +e
exec </dev/null
# copy eval datasets acc2 -> acc3, then push unified-eval on acc3 (no wait on acc2 slots)
DS="eyelock-eval-bundle eyelock-eval-code eyelock-eval-extra eyelock-eval-cx eyelock-eval-cx2 eyelock-eval-cx3 eyelock-eval-cx4 eyelock-eval-cx5 eyelock-eval-cx6 eyelock-eval-cx8 eyelock-eval-cx9"
for d in $DS; do
  D=/tmp/c_$d; rm -rf $D; mkdir -p $D
  kg 2 datasets download KUSER2/$d -p $D --unzip > $OUT/dl_$d.txt 2>&1
  echo "{\"title\":\"$d\",\"id\":\"KUSER3/$d\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > $D/dataset-metadata.json
  kg 3 datasets create -p $D > $OUT/cr_$d.txt 2>&1
  du -sh $D >> $OUT/sizes.txt; rm -rf $D
done
for d in $DS; do for i in $(seq 1 20); do sleep 15; kg 3 datasets status KUSER3/$d > $OUT/st_$d.txt 2>&1; grep -qi ready $OUT/st_$d.txt && break; done; cat $OUT/st_$d.txt >> $OUT/status_all.txt; done
K=/tmp/k3; rm -rf $K; cp -r proto/kaggle_eval/kernel_acc2 $K
sed -i 's/KUSER2/KUSER3/g' $K/kernel-metadata.json
sed -i 's#eyelock-unified-eval"#eyelock-unified-eval3"#; s#"title": "eyelock-unified-eval"#"title": "eyelock-unified-eval3"#' $K/kernel-metadata.json
kg 3 kernels push -p $K > $OUT/push.txt 2>&1
sleep 30; kg 3 kernels status KUSER3/eyelock-unified-eval3 >> $OUT/push.txt 2>&1
exit 0

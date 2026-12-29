set +e
exec </dev/null
# fix: bundle has sub-folders -> needs --dir-mode zip; then re-push unified-eval3 on acc3
d=eyelock-eval-bundle; D=/tmp/c_$d; rm -rf $D; mkdir -p $D
kg 2 datasets download KUSER2/$d -p $D --unzip > $OUT/dl.txt 2>&1
echo "{\"title\":\"$d\",\"id\":\"KUSER3/$d\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > $D/dataset-metadata.json
kg 3 datasets create -p $D --dir-mode zip > $OUT/cr.txt 2>&1
for i in $(seq 1 40); do sleep 15; kg 3 datasets status KUSER3/$d > $OUT/st.txt 2>&1; grep -qi ready $OUT/st.txt && break; done
cat $OUT/st.txt >> $OUT/cr.txt
K=/tmp/k3; rm -rf $K; cp -r proto/kaggle_eval/kernel_acc2 $K
sed -i 's/KUSER2/KUSER3/g; s#"title": "eyelock-unified-eval"#"title": "eyelock-unified-eval3"#; s#eyelock-unified-eval"#eyelock-unified-eval3"#' $K/kernel-metadata.json
kg 3 kernels push -p $K > $OUT/push.txt 2>&1
sleep 20; kg 3 kernels status KUSER3/eyelock-unified-eval3 >> $OUT/push.txt 2>&1
exit 0

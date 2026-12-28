set +e
exec </dev/null
# copy private dataset eyelock-saccadejs (sj_000-012.npz, 1.2 GB) acc1 -> acc3, acc4 (their 11 Dec upload failed on DNS)
D=/tmp/sj; rm -rf $D; mkdir -p $D
kg 1 datasets download KUSER1/eyelock-saccadejs -p $D --unzip > $OUT/dl.txt 2>&1
ls -l $D | tail -15 >> $OUT/dl.txt; du -sh $D >> $OUT/dl.txt
for a in 3 4; do
  echo "{\"title\":\"eyelock-saccadejs\",\"id\":\"KUSER$a/eyelock-saccadejs\",\"licenses\":[{\"name\":\"other\"}]}" > $D/dataset-metadata.json
  kg $a datasets create -p $D > $OUT/create$a.txt 2>&1
done
for a in 3 4; do for i in $(seq 1 20); do sleep 30; kg $a datasets status KUSER$a/eyelock-saccadejs > $OUT/status$a.txt 2>&1; grep -qi ready $OUT/status$a.txt && break; done; done
exit 0

set +e
exec </dev/null
D=$(mktemp -d)
kg 2 kernels output KUSER2/eyelock-resynth-p1long3h -p $D > $OUT/fetch.txt 2>&1
for k in 0 1; do mkdir -p $OUT/cfg$k; find $D -path "*cfg$k*" \( -name score.json -o -name "*.log" -o -name "*card*.json" \) -size -2000k -exec cp {} $OUT/cfg$k/ \; ; for f in $OUT/cfg$k/*.log; do [ -f "$f" ] && tail -40 "$f" > "$f.tail" && rm "$f"; done; done
ls -R $D | head -40 > $OUT/ls.txt
exit 0

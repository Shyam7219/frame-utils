set +e
exec </dev/null
for d in eyelock-eval-cx9 eyelock-eval-cx10; do kg 2 datasets files KUSER2/$d > $OUT/$d.txt 2>&1; done
exit 0

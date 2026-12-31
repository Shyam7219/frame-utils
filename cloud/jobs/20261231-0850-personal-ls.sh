# list personal dataset versions/files (acc3, read-only)
kg 3 datasets list --mine -s shyam-personal > $OUT/ds.txt 2>&1
kg 3 datasets files KUSER3/eyelock-shyam-personal > $OUT/files.txt 2>&1 || true
kg 3 datasets metadata KUSER3/eyelock-shyam-personal -p $OUT 2>&1 | tail -2
head -c 3000 $OUT/files.txt

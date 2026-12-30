set +e
exec </dev/null
kg 2 kernels push -p proto/kaggle_eval/kernel_detect > $OUT/push.txt 2>&1
exit 0

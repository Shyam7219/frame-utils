# ACC: 3
# SLOTS: 0
# WATCH: KUSER3/eyelock-personal-build
set +e
exec </dev/null
kg 3 kernels push -p train/personal/kaggle_build > $OUT/push.txt 2>&1
exit 0

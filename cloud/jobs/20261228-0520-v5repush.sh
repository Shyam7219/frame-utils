set +e
exec </dev/null
for k in eyelock-detect eyelock-unified-eval; do kg 2 kernels status KUSER2/$k >> $OUT/st.txt 2>&1; done
for a in 1 3 4; do kg $a kernels list --mine -s eyelock --page-size 5 >> $OUT/list$a.txt 2>&1; done
if ! grep -q RUNNING $OUT/st.txt && ! grep -q QUEUED $OUT/st.txt; then
  kg 2 kernels push -p proto/kaggle_eval/kernel_detect >> $OUT/push.txt 2>&1
  kg 2 kernels push -p proto/kaggle_eval/kernel_acc2 >> $OUT/push.txt 2>&1
fi
exit 0

# Mac session: Kaggle issue #1197 workaround (no docker_image, pinning latest, CLI>=2.2.6); batch TPU may queue long
set +e
kaggle --version
kg 1 kernels push -p cloud/jobs/tpuprobe2 --accelerator TpuV5E8
for i in $(seq 1 120); do s=$(kg 1 kernels status KUSER1/eyelock-tpu-r2 2>&1 | tail -1); echo "$(date -u +%H:%M) $s"; echo "$s" | grep -qE 'COMPLETE|ERROR|CANCEL' && break; sleep 45; done
mkdir -p /tmp/tpo && kg 1 kernels output KUSER1/eyelock-tpu-r2 -p /tmp/tpo >/dev/null 2>&1
python -c "import json,glob;[print(e['data'].rstrip()[:200]) for f in glob.glob('/tmp/tpo/*.log') for e in json.load(open(f)) if e['stream_name']=='stdout']"
kg 1 quota
exit 0

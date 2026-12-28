# Mac session: does TPU v5e-8 attach via API with latest CLI? (diagnostic, no training; gate not needed: no training launch)
set +e
kaggle --version
kg 4 kernels push -p cloud/jobs/tpuprobe --accelerator TpuV5E8
for i in $(seq 1 14); do s=$(kg 4 kernels status KUSER4/eyelock-tpu-gh 2>&1 | tail -1); echo "$s"; echo "$s" | grep -qE 'COMPLETE|ERROR' && break; sleep 40; done
mkdir -p /tmp/tpo && kg 4 kernels output KUSER4/eyelock-tpu-gh -p /tmp/tpo >/dev/null 2>&1
python -c "import json,glob;[print(e['data'].rstrip()[:200]) for f in glob.glob('/tmp/tpo/*.log') for e in json.load(open(f)) if e['stream_name']=='stdout']"
kg 4 quota
exit 0

# ACC: 3
# SLOTS: 2
# WATCH: KUSER1/eyelock-personal-ft-a
# WATCH: KUSER2/eyelock-personal-ft-b
# WATCH: KUSER3/eyelock-personal-ft-c
# WATCH: KUSER4/eyelock-personal-ft-d
set +e
exec </dev/null
# PERSONAL fine-tune on ALL 4 accounts (8 T4, 8 configs). Code = origin/main (de9cc12 + e1c025e), not this brain-state snapshot.
# 1) acc3 CPU kernel eyelock-personal-build (no GPU quota) -> sp_personal/sp_pairs/spev npz + spev_raw/<sess>.zip + report.json
# 2) + INIT ckpts flow_v9b0_best.pt (KUSER2/eyelock-eval-cx9) and flow_p1long3h_best.pt (= p1long3h flow_seed62_best.pt)
# 3) dataset eyelock-personal-npz created on acc1-4 (same files everywhere)
# 4) eyelock-personal-ft-a..d (acc1..4), 2 cfgs each, 1.5 h, SCORE_AFTER=1 (SCORE_SHYAM=1, SCORE_STRANGER=0)
# quota refusal on one account: logged to $OUT/quota_out.txt (brain merges into state.quota_out), other accounts still launch.
M=/tmp/m; rm -rf $M; mkdir -p $M
git fetch -q --depth 1 origin main && git archive FETCH_HEAD proto bench train | tar -x -C $M
git rev-parse --short FETCH_HEAD > $OUT/main_rev.txt
[ -f $M/train/personal/kaggle_build/build_personal_kernel.py ] || { echo "main code missing" > $OUT/FAIL.txt; exit 0; }

# 1) build on acc3 CPU: reuse the brain's 20270102-0830 build if it is COMPLETE or still running; push (new version) only if it errored/absent
kg 3 kernels status KUSER3/eyelock-personal-build > $OUT/build_status0.txt 2>&1
grep -qiE "complete|running|queued" $OUT/build_status0.txt || kg 3 kernels push -p $M/train/personal/kaggle_build > $OUT/build_push.txt 2>&1
ok=0
for i in $(seq 1 180); do sleep 30; kg 3 kernels status KUSER3/eyelock-personal-build > $OUT/build_status.txt 2>&1
  grep -qi "complete" $OUT/build_status.txt && { ok=1; break; }; grep -qiE "error|cancel" $OUT/build_status.txt && break; done
D=/tmp/pn; rm -rf $D; mkdir -p $D/o
kg 3 kernels output KUSER3/eyelock-personal-build -p $D/o > $OUT/build_dl.txt 2>&1
cp $D/o/report.json $OUT/report.json 2>/dev/null; tail -c 20000 $D/o/*.log > $OUT/build_log_tail.txt 2>/dev/null
if [ $ok != 1 ] || [ ! -f $D/o/sp_personal.npz ]; then echo "build not complete (ok=$ok) - no launch" > $OUT/FAIL.txt; exit 0; fi
mkdir -p $D/ds; cp $D/o/sp_personal.npz $D/o/sp_pairs.npz $D/o/spev.npz $D/o/report.json $D/ds/; cp $D/o/spev_raw/*.zip $D/ds/ 2>/dev/null

# 2) INIT ckpts
kg 2 datasets download KUSER2/eyelock-eval-cx9 -f flow_v9b0_best.pt -p $D/c9 > $OUT/ck_v9b0.txt 2>&1
f=$(find $D/c9 -name 'flow_v9b0_best.pt*' | head -1); case "$f" in *.zip) (cd $D/c9 && unzip -oq "$f"); f=$(find $D/c9 -name flow_v9b0_best.pt | head -1);; esac
[ -n "$f" ] && cp "$f" $D/ds/flow_v9b0_best.pt
kg 2 kernels output KUSER2/eyelock-resynth-p1long3h -p $D/p1 --file-pattern 'flow_seed62_best' > $OUT/ck_p1.txt 2>&1
f=$(find $D/p1 -name flow_seed62_best.pt | head -1)
[ -z "$f" ] && { kg 2 kernels output KUSER2/eyelock-resynth-p1long3h -p $D/p1 >> $OUT/ck_p1.txt 2>&1; f=$(find $D/p1 -name flow_seed62_best.pt | head -1); }
[ -n "$f" ] && cp "$f" $D/ds/flow_p1long3h_best.pt
# missing INIT: trainer prints "INIT_CKPT not found -> training from scratch" (visible in the kernel log); recorded here so the brain sees it first
for c in flow_v9b0_best.pt flow_p1long3h_best.pt; do [ -f $D/ds/$c ] || echo "MISSING $c" >> $OUT/FAIL_init.txt; done
ls -la $D/ds > $OUT/ds_files.txt; du -sh $D/ds >> $OUT/ds_files.txt

# 3) eyelock-personal-npz on all 4 accounts
for a in 1 2 3 4; do
  echo "{\"title\":\"eyelock-personal-npz\",\"id\":\"KUSER$a/eyelock-personal-npz\",\"licenses\":[{\"name\":\"CC0-1.0\"}]}" > $D/ds/dataset-metadata.json
  kg $a datasets create -p $D/ds > $OUT/npz_cr$a.txt 2>&1
  grep -qiE "already|exists" $OUT/npz_cr$a.txt && kg $a datasets version -p $D/ds -m "personal build $(date -u +%m%d-%H%M)" >> $OUT/npz_cr$a.txt 2>&1
done
for a in 1 2 3 4; do for i in $(seq 1 24); do sleep 15; kg $a datasets status KUSER$a/eyelock-personal-npz > $OUT/npz_st$a.txt 2>&1; grep -qi ready $OUT/npz_st$a.txt && break; done; done

# 4) per-account dataset availability -> drivers
for a in 1 2 3 4; do for x in eyelock-eval-bundle eyelock-eott eyelock-lppairs eyelock-cgpairs eyelock-columbia eyelock-saccadejs eyelock-eval-cx8; do
  kg $a datasets status KUSER$a/$x 2>&1 | grep -qi ready && echo "$a $x"; done; done > $OUT/ds_avail.txt
python3 - <<'P' > $OUT/gen.txt 2>&1
import json, os, subprocess
av = {}
for l in open(os.environ["OUT"] + "/ds_avail.txt"):
    a, x = l.split(); av.setdefault(int(a), []).append(x)
rep = {}
try: rep = json.load(open(os.environ["OUT"] + "/report.json"))
except Exception as e: print("no report.json", e)
verdict = (rep.get("pitch_sign_check") or {}).get("verdict", "unclear"); npairs = (rep.get("pairs") or {}).get("kept", 0)
PS = "-1" if verdict == "inverted" else "1"   # FAZE convention check from the builder; 'unclear' keeps 1 (smoke: consistent)
SPP = ".5" if npairs >= 200 else ("0.2" if npairs >= 50 else "0")   # few real pairs -> mostly pseudo-label redirection
print("report: pitch verdict", verdict, "PITCH_SIGN", PS, "real pairs", npairs, "SPP_P", SPP, "split", {k: v.get("n") for k, v in (rep.get("split") or {}).items()})
base = dict(BS="48", LR="1e-4", MAX_FLOW="12", PRIOR_P=".8", NONE_P=".1", CAM_P=".3", ID_P=".1", HEAD_TOL="6", MAXD="25", MPII_P=".6", USE_GI="0", USE_TG="0",
    CAM_W="3", TP_P=".3", WARP="bicubic", NOISE="1.25", NOISE_EDGE=".4", D_SN="0", D_CH="48", W_LID="2", MEET_P=".7", R1_GAMMA="1", PROBE_STEPS="150",
    EVAL_EVERY="500", SELFTEST="1", W_FMAG=".01", W_GAZE="5", W_SPEC="0", PREFETCH="8", PF_THREADS="3", SJ_P=".5", LOOKS_ONLY="sx,gi,tg", W_GRAIN="1.0",
    WARMUP="100", USE_SP="1", SPP_P=SPP, PITCH_SIGN=PS, SP_D_P=".5", VAL_SET="spva202612311354", SEL="gaze", PIPE_FIX="1", PASTE_MODE="eyeonly",
    W_ADV=".05", D_MATCH="1", D_ARCH="resnet34", ADV_START="300", ADV_RAMP="700", D_START="0", D_LR="1e-4",
    SCORE_SHYAM="1", SCORE_STRANGER="0")
# 8-way grid: account = INIT x mix, cfg0/cfg1 = LR 1e-4 / 3e-4
grid = {1: ("a", "flow_v9b0_best.pt", {"SP_P": ".5"}), 2: ("b", "flow_v9b0_best.pt", {"SP_ONLY": "1"}),
        3: ("c", "flow_p1long3h_best.pt", {"SP_P": ".5"}), 4: ("d", "flow_p1long3h_best.pt", {"SP_ONLY": "1"})}
for a, (t, init, mix) in grid.items():
    have = av.get(a, [])
    e = dict(base, INIT_CKPT=init, **mix, USE_SJ="1" if "eyelock-saccadejs" in have else "0", USE_CG="1" if "eyelock-cgpairs" in have else "0",
             USE_ET="1" if "eyelock-eott" in have else "0", CX_P=".3" if "eyelock-columbia" in have else "0")
    env = dict(os.environ, SCORE_AFTER="1", ENV0=json.dumps(dict(e, LR="1e-4")), ENV1=json.dumps(dict(e, LR="3e-4")), KUSER=f"KUSER{a}",
               KSLUG=f"eyelock-personal-ft-{t}", EXTRA_DS=",".join(["eyelock-personal-npz"] + have))
    r = subprocess.run(["python3", "/tmp/m/proto/r14_resynth/make_driver2.py", str(a), str(70 + 2 * a), "1.5"], env=env, capture_output=True, text=True)
    print(a, t, init, mix, "ds", have, r.returncode, r.stdout[-300:], r.stderr[-800:])
P
: > $OUT/quota_out.txt
for a in 1 2 3 4; do
  kg $a kernels push -p $M/proto/r14_resynth/kaggle_acc$a > $OUT/push$a.txt 2>&1
  grep -qi "quota" $OUT/push$a.txt && echo $a >> $OUT/quota_out.txt
done
sleep 60
for a in 1 2 3 4; do t=$(echo " a b c d" | cut -d' ' -f$((a+1))); kg $a kernels status KUSER$a/eyelock-personal-ft-$t >> $OUT/push$a.txt 2>&1; done
exit 0

"""EyeLock unattended orchestrator: runs every remaining step, retries failures, survives restarts (state in logs/orch_state.json).

A. TabletGaze conversion (CPU jobs, acc3 + acc4) -> download -> auto-retry missing people
B. Upload all people as private dataset 'eyelock-faces' (acc3, acc4 new; acc1, acc2 new version)
C. Multi-face GPU training: acc3 after warp, acc4 after seed1 run; acc1/acc2 already queued. Auto-retry errors.
D. When training is done: download -> soup + singles -> ONNX -> lab test + scorecard vs Locked Gaze
   -> promote only if better than the current model -> rebuild Windows zip -> logs/ORCH_REPORT.md
Run: .venv/bin/python train/orchestrator.py   (launchd keeps it alive via train/resume_watchers.sh)
"""
import os, sys, json, time, glob, shutil, subprocess, re, traceback
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(R)
V2 = "--v2" in sys.argv   # round 2: estimator-cleaned TabletGaze, 5 h runs, 50% MPII batches, best checkpoint on MPII only
V12 = "--v12" in sys.argv   # round 12 (19 Dec): GPUs 1+3 while r11 acc2/4 run - COMBINED fix: estimator warm-up + estimate detached from image losses
V11 = "--v11" in sys.argv or V12   # round 11: FIX THE DEAD GAZE/HEAD ESTIMATE (scientist 19 Dec): label weight up, estimator warm-up, checkpoint pick on p11/p12 (not the lab people), no teacher pairs
V10 = "--v10" in sys.argv or V11   # round 10: round-9 recipe + LivePortrait TEACHER PAIRS of Shyam (reading frame -> camera-look edit, judge-checked), TP_P per account
V9 = "--v9" in sys.argv or V10   # round 9: PERSONAL - fine-tune our best model mostly on Shyam's own recordings (person-specific eyes), 1.5 h runs
V8 = "--v8" in sys.argv or V9   # round 8: new people for LOOKS only (gaze labels of sj/sx/gi ignored), gentler LR, 2 h runs, promotion also needs unseen-webcam win
V7 = "--v7" in sys.argv or V8   # round 7: round 6 + SaccadeJS appearance-only reserve (dot labels failed, estimators agree; label loss off) + bad-webcam degradations (DEG_P)
V6 = "--v6" in sys.argv or V7   # round 6: round-5 recipe + GI4E (92 people) + SaccadeJS (~1,700 people, fitted-geometry labels)
V5 = "--v5" in sys.argv or V6   # round 5: round-4 recipe + EOTT (30 verified webcam people) + selection estimator trained with EOTT too
V4 = "--v4" in sys.argv or V5   # round 4: warp + eye-region loss + camera-target pairs + pick best by eye-contact accuracy, no TabletGaze, personal data on all accounts
V3 = "--v3" in sys.argv or V4   # round 3: warp output (moves real eye pixels) + gaze loss from our own estimator, data as round 2
if V3: V2 = False
SFX = "_v12" if V12 else "_v11" if V11 else "_v10" if V10 else "_v9" if V9 else "_v8" if V8 else "_v7" if V7 else "_v6" if V6 else "_v5" if V5 else "_v4" if V4 else "_v3" if V3 else "_v2" if V2 else ""
PY = f"{R}/.venv/bin/python"; KG = f"{R}/.venv/bin/kaggle" if os.path.exists(f"{R}/.venv/bin/kaggle") else (__import__("shutil").which("kaggle") or "kaggle"); STATE = f"{R}/logs/orch{SFX}_state.json"; LOG = f"{R}/logs/orch{SFX}.log"
TG = f"{R}/data_raw/tabletgaze_clean" if V2 or V3 else f"{R}/data_raw/tabletgaze"; os.makedirs(TG, exist_ok=True)
OUTP = "mf12" if V12 else "mf11" if V11 else "mf10" if V10 else "mf9" if V9 else "mf8" if V8 else "mf7" if V7 else "mf6" if V6 else "mf5" if V5 else "mf4" if V4 else "mf3" if V3 else "mf2" if V2 else "mf"; HOURS = "4.0" if V3 else "5.0" if V2 else "2.0"; DONE = f"{R}/logs/.orch{SFX}_done"; REPORT = f"{R}/logs/ORCH_REPORT{SFX}.md"
TG_PLAN = {3: (22, 34), 4: (8, 21)}                 # people still being converted, per account
MF = {1: ("16", "nome"), 2: ("17", "nome"), 3: ("15", "me"), 4: ("18", "me")} if V2 else {1: ("6", "nome"), 2: ("7", "nome"), 3: ("5", "me"), 4: ("8", "me")}   # account -> (seed, with personal data?)
GATE = {} if V2 else {3: "eyelock-warp-train", 4: "eyelock-twoeye-train-b"}               # GPU job that must finish before multi-face starts there
if V3: MF = {2: ("23", "nome"), 3: ("21", "me"), 4: ("22", "me")}; GATE = {}
if V4: MF = {1: ("41", "me"), 2: ("42", "me"), 4: ("43", "me"), 3: ("44", "me")}; GATE = {3: "eyelock-warp3-train"}   # acc3 starts after its round-3 run
R4_ENV = '{"EYE_W": 1, "CAM_W": 2, "CAM_P": 0.3, "SEL": "gaze", "USE_TG": 0, "TRAIN_GN": 1}'
EXTRA = "eyelock-columbia" if V4 else ""
if V5:
    MF = {1: ("51", "me"), 2: ("52", "me"), 4: ("54", "me"), 3: ("53", "me")}; GATE = {}   # acc3 has no GPU quota until the weekly reset -> its job moves to a free account
    R4_ENV = '{"EYE_W": 1, "CAM_W": 2, "CAM_P": 0.3, "SEL": "gaze", "USE_TG": 0, "TRAIN_GN": 1, "GS_ET": 1}'; EXTRA = "eyelock-columbia,eyelock-eott"
if V6:
    MF = {1: ("61", "me"), 2: ("62", "me"), 3: ("63", "me"), 4: ("64", "me")}; GATE = {}
    EXTRA = "eyelock-columbia,eyelock-eott,eyelock-gi4e,eyelock-saccadejs,eyelock-init"
if V7:
    MF = {1: ("71", "me"), 2: ("72", "me"), 3: ("73", "me"), 4: ("74", "me")}
    R4_ENV = '{"EYE_W": 1, "CAM_W": 2, "CAM_P": 0.3, "SEL": "gaze", "USE_TG": 0, "TRAIN_GN": 1, "GS_ET": 1, "USE_SX": 1, "DEG_P": 0.25}'
if V8:
    MF = {1: ("81", "me"), 2: ("82", "me"), 3: ("83", "me"), 4: ("84", "me")}; HOURS = "2.0"   # best val came in the first ~1 h of every 4 h run
if V9: MF = {1: ("91", "me"), 2: ("92", "me"), 3: ("93", "me"), 4: ("94", "me")}; HOURS = "1.5"
if V10: MF = {1: ("101", "me"), 2: ("102", "me"), 3: ("103", "me"), 4: ("104", "me")}; EXTRA += ",eyelock-lppairs"
if V11: MF = {1: ("111", "me"), 2: ("112", "me"), 3: ("113", "me"), 4: ("114", "me")}; HOURS = "2.5"
if V12: MF = {1: ("121", "me"), 3: ("123", "me")}
SLUG = "eyelock-r12-train" if V12 else "eyelock-r11-train" if V11 else "eyelock-r10-train" if V10 else "eyelock-r9-train" if V9 else "eyelock-r8-train" if V8 else "eyelock-r7-train" if V7 else "eyelock-r6-train" if V6 else "eyelock-r5-train" if V5 else "eyelock-r4-train" if V4 else "eyelock-warp3-train" if V3 else "eyelock-multiface-train"; KDIR = "kaggle_r12_acc" if V12 else "kaggle_r11_acc" if V11 else "kaggle_r9_acc" if V9 else "kaggle_r8_acc" if V8 else "kaggle_r7_acc" if V7 else "kaggle_r6_acc" if V6 else "kaggle_r5_acc" if V5 else "kaggle_r4_acc" if V4 else "kaggle_warp3_acc" if V3 else "kaggle_multiface_acc"
INIT_ACC = {1, 2, 3, 4} if V9 else {2, 3, 4} if V7 else {3, 4} if V6 else set()   # these jobs fine-tune OUR current best (dataset eyelock-init) instead of plain ST-ED
def env_for(n):
    if not V4: return "{}"
    e = json.loads(R4_ENV)
    if n in INIT_ACC: e["INIT"] = 1
    if V9:   # personal: mostly Shyam's own frames, gentle LR from our best; vary the personal share + camera-target share per account
        e.update(LOOKS_ONLY="sj,sx,gi", USE_SX=1, LR=3e-5, ME_P={1: 0.6, 2: 0.8, 3: 0.95, 4: 0.8}[n], CAM_P={1: 0.3, 2: 0.3, 3: 0.3, 4: 0.6}[n]); e.pop("DEG_P", None)
        if V11:   # acc1/2 repair our best model's estimator; acc3/4 start from public ST-ED (its estimator works) with a stronger label loss
            e.update(ME_P=0.1, TP_P=0, CAM_P=0.3, VAL_SET="p11,p12", LBL_W={1: 10, 2: 10, 3: 3, 4: 10}[n], EST_PRE={1: 2000, 2: 2000, 3: 0, 4: 0}[n], DETACH_EST={1: 0, 2: 1, 3: 0, 4: 1}[n])
            if n in (3, 4): e.pop("INIT", None); e["LR"] = 1e-4
            if V12: e.update(LBL_W=10, DETACH_EST=1, EST_PRE={1: 2000, 3: 3000}[n])
            return json.dumps(e)
        if V10: e.update(ME_P={1: 0.2, 2: 0.3, 3: 0.3, 4: 0.2}[n], TP_P={1: 0.2, 2: 0.35, 3: 0.5, 4: 0.35}[n], CAM_P=0.3, DEG_P={1: 0, 2: 0, 3: 0, 4: 0.25}[n])
        return json.dumps(e)
    if V8:
        e.update(LOOKS_ONLY="sj,sx,gi", USE_SX=1)
        if n in INIT_ACC: e["LR"] = 3e-5
        if n == 2: e.update(MASK_W=1.0, MAX_SHIFT=0.5)   # move-first
        if n == 4: e["DEG_P"] = 0.25                      # bad-webcam robustness
        else: e.pop("DEG_P", None)
        return json.dumps(e)
    if V7 and n in (2, 4): e.update(MASK_W=1.0, MAX_SHIFT=0.5)   # move-first: real pixels moved, painting only where it must (live test 12 Dec)
    return json.dumps(e)
BASE = dict(score_mean=0.882, lab_contact=6.99)     # current shipped model: mf3_acc3 (promoted 8 Dec 22:44)
if os.path.exists(f"{R}/logs/current_model.json"): BASE = json.load(open(f"{R}/logs/current_model.json"))   # follows every later promotion


def log(*a):
    s = time.strftime("%m-%d %H:%M ") + " ".join(str(x) for x in a); print(s, flush=True); open(LOG, "a").write(s + "\n")


def load(): return json.load(open(STATE)) if os.path.exists(STATE) else {}
def save(st): json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)
USERS = {n: os.environ.get(f"KAGGLE_{n}_USER", "") for n in (1, 2, 3, 4)}   # real names: env (GitHub secrets) or local .kaggle_userN
def tok(n):  # env var first (cloud / GitHub Actions), then local .env
    if os.environ.get(f"KAGGLE_{n}_KEY"): return os.environ[f"KAGGLE_{n}_KEY"]
    return next(l.split("=", 1)[1].strip() for l in open(f"{R}/.env") if l.startswith(f"KAGGLE_{n}_KEY="))
def user(n): return open(f"{R}/.kaggle_user{n}").read().strip() if os.path.exists(f"{R}/.kaggle_user{n}") else USERS[n]


def _real(args):  # placeholders KUSER1..4 -> real usernames; push/create dirs copied with metadata filled in
    import shutil, tempfile
    args = [re.sub(r"KUSER([1-4])", lambda m: user(int(m.group(1))), a) for a in args]
    if any(a in ("push", "create", "version") for a in args) and "-p" in args:
        i = args.index("-p") + 1; tmp = tempfile.mkdtemp(); d = f"{tmp}/k"; shutil.copytree(args[i], d, symlinks=True)
        for f in os.listdir(d):
            if f.endswith("metadata.json"):
                t = open(f"{d}/{f}").read(); open(f"{d}/{f}", "w").write(re.sub(r"KUSER([1-4])", lambda m: user(int(m.group(1))), t))
        args[i] = d
    return args


def kg(n, *args, timeout=1800):
    args = _real(list(args))
    for a in range(4):
        try:
            r = subprocess.run([KG, *args], env=dict(os.environ, KAGGLE_API_TOKEN=tok(n)), capture_output=True, text=True, timeout=timeout)
            out = r.stdout + r.stderr
            if "ConnectionError" in out or "Max retries" in out or "timed out" in out: raise RuntimeError(out[-200:])
            return out
        except Exception as e: log(f"kaggle acc{n} {args[:2]} retry {a}: {e}"); time.sleep(30)
    return ""


def status(n, slug):
    m = re.search(r"QUEUED|RUNNING|COMPLETE|ERROR|CANCEL\w*", kg(n, "kernels", "status", f"{user(n)}/{slug}", timeout=120))
    return m.group(0) if m else "UNKNOWN"


def sh(cmd, timeout=7200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=R); return r.stdout + r.stderr


# ---------------------------------------------------------------- A. TabletGaze conversion
def have_people(): return sorted(int(re.search(r"(\d+)", os.path.basename(f)).group(1)) for f in glob.glob(f"{TG}/tabletgaze_*.npz"))


def step_tabletgaze(st):
    if V2 or V3: return True   # cleaned data already local
    if st.get("tg_done"): return True
    all_done = True
    for n, (lo, hi) in TG_PLAN.items():
        key = f"tg_acc{n}"
        if st.get(key) == "done": continue
        s = status(n, "eyelock-tabletgaze")
        if s in ("COMPLETE", "ERROR") or s.startswith("CANCEL"):
            tmp = f"{R}/logs/tg_dl_acc{n}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
            kg(n, "kernels", "output", f"{user(n)}/eyelock-tabletgaze", "-p", tmp)
            for f in glob.glob(f"{tmp}/tabletgaze_*.npz"): shutil.move(f, f"{TG}/{os.path.basename(f)}")
            missing = [p for p in range(lo, hi + 1) if p not in have_people()]
            log(f"TabletGaze acc{n} {s}; missing {missing}")
            if not missing or (s == "COMPLETE" and st.get(f"{key}_retries", 0) >= 1) or st.get(f"{key}_retries", 0) >= 3:
                st[key] = "done"; save(st); continue
            st[f"{key}_retries"] = st.get(f"{key}_retries", 0) + 1; save(st)
            d = f"{R}/train/kaggle_tabletgaze/acc{n}"; tpl = open(f"{R}/train/kaggle_tabletgaze/tg_template.py").read()
            open(f"{d}/tabletgaze.py", "w").write(tpl.replace("__SUBJ__", ",".join(map(str, missing))))
            log(f"TabletGaze acc{n}: re-push for {missing} -> {kg(n, 'kernels', 'push', '-p', d)[-90:]}")
        all_done = False
    if all_done:
        st["tg_done"] = True; save(st); log(f"TabletGaze ready: {len(have_people())} people {have_people()}")
    return all_done


# ---------------------------------------------------------------- B. faces dataset on every account
def step_dataset(st):
    if V3: st["ds_done"] = True; return True   # round-2 datasets are already uploaded and ready on every account
    if st.get("ds_done"): return True
    if V2 and not os.path.exists(f"{TG}/clean_report.json"): return False   # cleaning still running
    for n in (3, 4, 1, 2):
        if st.get(f"ds_acc{n}"): continue
        d = f"{R}/logs/faces_ds_acc{n}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        for f in glob.glob(f"{TG}/tabletgaze_*.npz"): os.link(f, f"{d}/{os.path.basename(f)}")
        json.dump(dict(title="eyelock-faces", id=f"{user(n)}/eyelock-faces", licenses=[dict(name="other")]), open(f"{d}/dataset-metadata.json", "w"))
        exists = "ready" in kg(n, "datasets", "status", f"{user(n)}/eyelock-faces", timeout=120)
        out = kg(n, "datasets", "version", "-p", d, "-m", f"{len(have_people())} people") if exists else kg(n, "datasets", "create", "-p", d)
        ok = any(w in out for w in ("successfully", "being created", "Dataset version is being created", "Your private Dataset"))
        log(f"dataset acc{n} {'version' if exists else 'create'}: {out.strip()[-120:]}")
        if ok: st[f"ds_acc{n}"] = True; save(st)
        else: return False
    for _ in range(40):   # wait until processed
        if all("ready" in kg(n, "datasets", "status", f"{user(n)}/eyelock-faces", timeout=120) for n in ((1, 2, 3, 4) if V2 else (3, 4))): break
        time.sleep(30)
    st["ds_done"] = True; save(st); return True


# ---------------------------------------------------------------- C. multi-face GPU runs
# A job stuck in one account's GPU queue moves to any free account (8 Dec: acc2 sat QUEUED 7 h while others were idle).
KNOWN_GPU = ["eyelock-r7-train", "eyelock-r7-train-m", "eyelock-r6-train", "eyelock-r6-train-m", "eyelock-r5-train", "eyelock-r5-train-m", "eyelock-r4-train", "eyelock-r4-train-m", "eyelock-warp3-train", "eyelock-multiface-train", "eyelock-warp-train", "eyelock-twoeye-train-b"]
MOVE_AFTER = 1800   # seconds QUEUED before moving


def host(st, n): return st.get(f"host_acc{n}", [n, SLUG, KDIR])   # (account it runs on, kernel slug, driver dir prefix)


def free(st, h):
    for m in MF:   # h owes its own pending job, or already hosts someone else's
        if m == h and host(st, m)[0] == h and st.get(f"mf_acc{m}", "waiting") in ("waiting", "pushed"): return False
        if m != h and host(st, m)[0] == h and st.get(f"mf_acc{m}") == "pushed": return False
    if time.time() - st.get(f"noquota_acc{h}", 0) < 3 * 3600: return False   # weekly 30 h GPU quota used up (re-check every 3 h: the reset time is not published)
    return not any(status(h, s) in ("QUEUED", "RUNNING") for s in KNOWN_GPU)


def maybe_move(st, n, seed, me, now=False):
    q = st.setdefault(f"queued_since_acc{n}", time.time()); save(st)
    if time.time() - q < MOVE_AFTER and not now: return False
    for h in (1, 2, 3, 4):
        if h == n or not free(st, h): continue
        sl, kd = SLUG + "-m", KDIR.replace("_acc", "m_acc")
        out = sh(f"KSLUG={sl} KDIR={kd} WARP={1 if V3 else 0} INNER_ENV='{env_for(n)}' EXTRA_DS={EXTRA} {PY} train/make_multiface_driver.py {h} {seed} {HOURS} {me}")
        out = kg(h, "kernels", "push", "-p", f"train/{kd}{h}", "--accelerator", "NvidiaTeslaT4")
        log(f"acc{n} job (seed {seed}) {'no GPU quota' if now else f'QUEUED {int((time.time() - q) / 60)} min'} -> moved to free acc{h}: {out.strip()[-80:]}")
        if "GPU quota" in out: st[f"noquota_acc{h}"] = time.time(); save(st); continue
        if "successfully" in out: st[f"host_acc{n}"] = [h, sl, kd]; save(st); return True
    return False


def step_training(st):
    for n, (seed, me) in MF.items():
        key = f"mf_acc{n}"; cur = st.get(key, "waiting" if V2 or V3 or n not in (1, 2) else "pushed")
        if cur == "waiting":
            if not st.get("ds_done"): continue
            g = status(n, GATE[n]) if n in GATE else "NONE"
            if g in ("QUEUED", "RUNNING", "UNKNOWN"): continue
            out = sh(f"KSLUG={SLUG} KDIR={KDIR} WARP={1 if V3 else 0} INNER_ENV='{env_for(n)}' EXTRA_DS={EXTRA} {PY} train/make_multiface_driver.py {n} {seed} {HOURS} {me}"); log(f"acc{n} driver: {out.strip()[-80:]}")
            out = kg(n, "kernels", "push", "-p", f"train/{KDIR}{n}", "--accelerator", "NvidiaTeslaT4"); log(f"acc{n} multi-face push: {out.strip()[-90:]}")
            if "successfully" in out: st[key] = "pushed"; st[f"queued_since_acc{n}"] = time.time(); save(st)   # queue clock starts at THIS push (an old value moved a 1-min queue, 12 Dec)
            elif "GPU quota" in out:   # this account is out of GPU hours: run the job on another account
                st[f"noquota_acc{n}"] = time.time(); save(st)
                if maybe_move(st, n, seed, me, now=True): st[key] = "pushed"; st[f"old_deleted_acc{n}"] = True; save(st)
            continue
        if cur == "pushed":
            h, sl, kd = host(st, n); s = status(h, sl)
            if s == "QUEUED" and h == n: maybe_move(st, n, seed, me); continue
            if h != n and s == "RUNNING" and not st.get(f"old_deleted_acc{n}") and status(n, SLUG) != "QUEUED": st[f"old_deleted_acc{n}"] = True; save(st); log(f"acc{n} original kernel not queued (ran or finished) -> NOT deleted")
            if h != n and s == "RUNNING" and not st.get(f"old_deleted_acc{n}"):   # moved run started: drop the stale queued copy (only if it is still QUEUED)
                log(f"acc{n} delete stale queued kernel: {kg(n, 'kernels', 'delete', '-y', f'{user(n)}/{SLUG}').strip()[-80:]}"); st[f"old_deleted_acc{n}"] = True; save(st)
            if s == "COMPLETE":
                d = f"{R}/train/outputs/{OUTP}_acc{n}"; os.makedirs(d, exist_ok=True); kg(h, "kernels", "output", f"{user(h)}/{sl}", "-p", d, "--file-pattern", r"(_best\.pt|\.log|_log\.json)$", timeout=7200)
                ck, trunc = [], False
                for c in glob.glob(f"{d}/*_best.pt"):   # slow/flaky internet can leave a truncated file: verify it loads
                    try:
                        import torch; torch.load(c, map_location="cpu", weights_only=False); ck.append(c)
                    except Exception as e:
                        log(f"acc{n} {os.path.basename(c)} incomplete ({os.path.getsize(c) // 1000000} MB): {str(e)[:60]} -> re-download next loop"); os.remove(c); trunc = True
                for f in glob.glob(f"{d}/*.kaggle-partial"): os.remove(f)
                if trunc: continue   # stay 'pushed'; re-download in 5 min
                if ck:
                    log(f"acc{n} multi-face COMPLETE, checkpoints {[os.path.basename(c) for c in ck]}")
                    st[key] = "done"; st.setdefault("first_done", time.time()); save(st); continue
                s = "ERROR"; log(f"acc{n} run on acc{h} finished WITHOUT a checkpoint (crash) -> treat as error")
            if s == "ERROR" or s.startswith("CANCEL"):
                r = st.get(f"{key}_retries", 0)
                if r < 2:
                    st[f"{key}_retries"] = r + 1; save(st)
                    sh(f"KSLUG={sl} KDIR={kd} WARP={1 if V3 else 0} INNER_ENV='{env_for(n)}' EXTRA_DS={EXTRA} {PY} train/make_multiface_driver.py {h} {seed} {HOURS} {me}")   # fresh driver = latest trainer fixes
                    log(f"acc{n} multi-face {s} -> retry {r + 1} on acc{h}: {kg(h, 'kernels', 'push', '-p', f'train/{kd}{h}', '--accelerator', 'NvidiaTeslaT4').strip()[-80:]}")
                else: st[key] = "failed"; save(st); log(f"acc{n} multi-face failed after retries")
    states = [st.get(f"mf_acc{n}", "") for n in MF]
    if all(s in ("done", "failed") for s in states): return True
    # don't wait forever for accounts stuck in the GPU queue: 5 h after the first finished run, go with what we have
    return "done" in states and time.time() - st.get("first_done", time.time()) > 7 * 3600


# ---------------------------------------------------------------- D. evaluate + promote
def step_finish(st):
    import torch
    cks = sorted(glob.glob(f"{R}/train/outputs/{OUTP}_acc*/*_best.pt"))
    if not cks: log("no multi-face checkpoints; nothing to evaluate"); return True
    sds = [torch.load(c, map_location="cpu", weights_only=False) for c in cks]
    cands = {}
    if len(sds) > 1:
        soup = {"encoder": {}, "decoder": {}, "bottleneck": [1, 4]}
        if all(s.get("warp") for s in sds): soup["warp"] = {}
        for part in ("encoder", "decoder") + (("warp",) if "warp" in soup else ()):
            for k in sds[0][part]:
                t = sds[0][part][k]; soup[part][k] = (sum(s[part][k].float() for s in sds) / len(sds)).to(t.dtype) if t.is_floating_point() else t
        torch.save(soup, f"{R}/models_ours/{OUTP}_soup.pt"); cands[f"{OUTP}_soup"] = f"{R}/models_ours/{OUTP}_soup.pt"
    for c in cks:
        nm = os.path.basename(os.path.dirname(c)); torch.save(torch.load(c, map_location="cpu", weights_only=False), f"{R}/models_ours/{nm}.pt"); cands[nm] = f"{R}/models_ours/{nm}.pt"
    res = {}
    for nm, p in cands.items():
        log(f"export {nm}: {sh(f'{PY} train/export_onnx.py {p} models_ours/{nm}.onnx').strip().splitlines()[-1][:120]}")
        sh(f"PER_SUBJECT=60 {PY} bench/ours_bench.py models_ours/{nm}.onnx"); lab = json.load(open(f"{R}/bench/ours_results.json"))["ours"]
        shutil.copy(f"{R}/bench/ours_results.json", f"{R}/bench/ours_results_{nm}.json")
        sh(f"DEGRADE=1 PER_SUBJECT=40 {PY} bench/ours_bench.py models_ours/{nm}.onnx"); bad = json.load(open(f"{R}/bench/ours_results_deg.json"))["ours"]["eye_contact_err"]   # info only (bad webcam conditions)
        sh(f"{PY} bench/webcam_bench.py models_ours/{nm}.onnx"); wc = json.load(open(f"{R}/bench/webcam_results.json"))["ours"]   # unseen webcam people (40 held-out SaccadeJS), info only
        shutil.copy(f"{R}/bench/webcam_results.json", f"{R}/bench/webcam_results_{nm}.json")
        out = sh(f"EYELOCK_OURS_MODEL={R}/models_ours/{nm}.onnx {PY} train/score_ours.py {R}")
        sc = {m.group(1): float(m.group(2)) for m in re.finditer(r"\[(rec1|rec3|recwin)\] OURS vs LG v1: score=([\d.]+)", out)}
        res[nm] = dict(lab_contact=lab["eye_contact_err"], lab_redirect=lab["redirect_err"], lab_bad=bad, lab_j3=lab.get("eye_contact_err_j3", 0), web_j1=wc["eye_contact_j1"], web_j3=wc["eye_contact_j3"], **sc, score_mean=sum(sc.values()) / max(len(sc), 1) if sc else 9)
        log(f"{nm}: lab eye-contact {lab['eye_contact_err']:.2f} deg (LG 3.45, current {BASE['lab_contact']}) | bad-webcam {bad:.2f} (LG 3.85) | ETH judge {lab.get('eye_contact_err_j3', 0):.2f} (LG 6.91) | unseen webcam people {wc['eye_contact_j1']:.2f}/{wc['eye_contact_j3']:.2f} (LG 3.74/6.84, current 7.42/11.09) | scorecard {sc} mean {res[nm]['score_mean']:.3f} (current {BASE['score_mean']})")
    json.dump(res, open(f"{R}/bench/{OUTP}_results.json", "w"), indent=1)
    best = min(res, key=lambda k: res[k]["score_mean"] + 0.05 * res[k]["lab_contact"])
    b = res[best]; promote = b["score_mean"] < BASE["score_mean"] and b["lab_contact"] < BASE["lab_contact"] and (not V8 or b.get("web_j1", 99) < BASE.get("web_j1", 7.42))   # round 8+: must also win on the 40 unseen webcam people
    if promote:
        shutil.copy(f"{R}/models_ours/twoeye.onnx", f"{R}/models_ours/twoeye_prev.onnx"); shutil.copy(f"{R}/models_ours/{best}.onnx", f"{R}/models_ours/twoeye.onnx")
        shutil.copy(f"{R}/models_ours/twoeye.onnx", f"{R}/windows_ours/models/twoeye.onnx"); shutil.copy(f"{R}/eyelock_ours.py", f"{R}/windows_ours/eyelock_ours.py")
        sh(f"cd windows_ours && rm -f ../dist/EyeLock-Ours-Windows.zip && zip -qr ../dist/EyeLock-Ours-Windows.zip . -x '__pycache__/*'")
        json.dump(dict(name=best, score_mean=round(b["score_mean"], 3), lab_contact=round(b["lab_contact"], 2), web_j1=round(b.get("web_j1", 7.42), 2), promoted=time.strftime("%d %b %H:%M")), open(f"{R}/logs/current_model.json", "w"))
    rep = [f"# EyeLock multi-face results ({time.strftime('%d %b %H:%M')})", "", "| model | lab eye-contact deg (LG 3.45) | bad-webcam eye-contact deg (LG 3.85, current 7.14) | ETH-XGaze judge eye-contact deg (LG 6.91, current 10.57) | lab redirect deg (LG 5.12) | rec1 | rec3 | recwin | scorecard mean (LG 1.0) | unseen webcam people j1/j3 (LG 3.74/6.84) |", "|---|---|---|---|---|---|---|---|---|---|",
           f"| current shipped | {BASE["lab_contact"]} | 7.14 | 10.57 | 10.43 | 0.906 | 0.787 | 0.883 | {BASE['score_mean']} | 7.42/11.09 |"]
    rep += [f"| {k} | {v['lab_contact']:.2f} | {v.get('lab_bad', 0):.2f} | {v.get('lab_j3', 0):.2f} | {v['lab_redirect']:.2f} | {v.get('rec1', 0):.3f} | {v.get('rec3', 0):.3f} | {v.get('recwin', 0):.3f} | {v['score_mean']:.3f} | {v.get('web_j1', 0):.2f}/{v.get('web_j3', 0):.2f} |" for k, v in res.items()]
    rep += ["", f"Best: **{best}** -> {'PROMOTED to models_ours/twoeye.onnx + Windows zip rebuilt (old kept as twoeye_prev.onnx)' if promote else 'NOT promoted (not better on both tests); current model kept'}"]
    open(REPORT, "w").write("\n".join(rep) + "\n"); log("REPORT written: logs/ORCH_REPORT.md; promoted" if promote else "REPORT written; kept current model")
    return True


def main():
    log("orchestrator start")
    while True:
        st = load()
        try:
            tg = step_tabletgaze(st); ds = tg and step_dataset(st); tr = step_training(st)   # training is watched (and retried) even while data is still converting
            if ds and tr and not st.get("finished"):
                step_finish(st); st["finished"] = True; save(st); open(DONE, "w").write("ok"); log("ALL DONE"); return
        except Exception: log("error (will retry next loop):", traceback.format_exc()[-600:])
        log("heartbeat", {k: v for k, v in st.items() if not k.endswith("retries") and k != "first_done"})
        time.sleep(300)


if __name__ == "__main__":
    main()

"""Make a TPU (PyTorch/XLA) version of the two-eye redraw trainer from train/kaggle_twoeye/inner_twoeye.py.
Same data, losses, chunked resume. Changes: XLA device, bf16 autocast, no GradScaler/DataParallel, one graph sync per step,
metrics kept on-device until logging, LR changed only at a few steps (each LR change recompiles on XLA).
Falls back to CPU when torch_xla is missing, so it can be smoke-tested anywhere.
usage: python train/make_tpu_trainer.py OUT.py [SEED] [HOURS]"""
import sys, os, re, ast
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1]; seed = sys.argv[2] if len(sys.argv) > 2 else "10"; hours = sys.argv[3] if len(sys.argv) > 3 else "2.0"
s = open(f"{R}/train/kaggle_twoeye/inner_twoeye.py").read()


def rep(a, b, count=1):
    global s
    n = s.count(a); assert n == count, (n, a[:70]); s = s.replace(a, b)


s = s.replace('HOURS = float(os.environ.get("HOURS", "5.0"))', f'HOURS = float(os.environ.get("HOURS", "{hours}"))')
s, n = re.subn(r'SEED = int\(os\.environ\.get\("SEED", "\d+"\)\)', f'SEED = int(os.environ.get("SEED", "{seed}"))', s); assert n == 1
rep('RUN = os.environ.get("RUN", f"seed{SEED}")', 'RUN = os.environ.get("RUN", f"tpu_seed{SEED}")')
rep("import lpips\n", '''import lpips
try:
    import torch_xla, torch_xla.core.xla_model as xm
    DEV = torch_xla.device(); SYNC = xm.mark_step; AC = "xla"; XSAVE = xm.save; print("XLA device:", DEV, flush=True)
except ImportError:
    DEV = torch.device("cpu"); SYNC = lambda: None; AC = "cpu"; XSAVE = torch.save; print("torch_xla missing -> CPU", flush=True)
class Wrap(nn.Module):
    def __init__(self, m): super().__init__(); self.module = m
    def forward(self, *a): return self.module(*a)
class NoScaler:
    def state_dict(self): return {}
    def load_state_dict(self, d): pass
''')
rep("torch.from_numpy(np.stack(v)).cuda(non_blocking=True)", "torch.from_numpy(np.stack(v)).to(DEV)")
rep("enc, dec = nn.DataParallel(enc.cuda()), nn.DataParallel(dec.cuda())", "enc, dec = Wrap(enc.to(DEV)), Wrap(dec.to(DEV))")
rep('lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()', 'lp = lpips.LPIPS(net="alex", verbose=False).to(DEV).eval()')
rep("return loss, dict(l1_redirect=l1b.item(), lpips_redirect=lpb.item(), l1_rec=l1r.item(), label=lbl.item(), cons=cons.item())",
    "return loss, dict(l1_redirect=l1b.detach(), lpips_redirect=lpb.detach(), l1_rec=l1r.detach(), label=lbl.detach(), cons=cons.detach())")
rep("scaler = torch.cuda.amp.GradScaler()", "scaler = NoScaler()")
rep('with torch.autocast("cuda", dtype=torch.float16):\n        loss, m = step(a, b, la, lb)',
    'with torch.autocast(AC, dtype=torch.bfloat16):\n        loss, m = step(a, b, la, lb)')
rep('with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):', 'with torch.no_grad(), torch.autocast(AC, dtype=torch.bfloat16):')
rep("opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 5.0); scaler.step(opt); scaler.update(); it += 1",
    "opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step(); SYNC(); it += 1")
rep('    for g_ in opt.param_groups: g_["lr"] =', '    if (it < 500 and it % 100 == 0) or it % 1000 == 0:\n      for g_ in opt.param_groups: g_["lr"] =')
rep("for _ in range(8): vm.append(step(*batch(VAL, BS), train=False)[1])",
    "for _ in range(8): vm.append({k_: float(v_) for k_, v_ in step(*batch(VAL, BS), train=False)[1].items()})")
rep("        v = {k: float(np.mean([x[k] for x in vm])) for k in vm[0]};", "        m = {k_: float(v_) for k_, v_ in m.items()}; v = {k: float(np.mean([x[k] for x in vm])) for k in vm[0]};")
s = s.replace("    torch.save(dict(enc=", "    XSAVE(dict(enc=").replace('    torch.save({"encoder"', '    XSAVE({"encoder"')
assert "XSAVE(dict(enc=" in s and 'XSAVE({"encoder"' in s
rep("print(f\"it {it} h {(time.time()-t0)/3600:.2f}", "print(f\"[{AC}] {it / max((time.time() - t0) / 3600, 1e-6):.0f} it/h | it {it} h {(time.time()-t0)/3600:.2f}")
ast.parse(s); open(out, "w").write(s); print("wrote", out, len(s), "chars")

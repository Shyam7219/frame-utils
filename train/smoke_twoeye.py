import sys, os, numpy as np, h5py, torch, cv2
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{R}/benchdata/STED-gaze")
from core import DefaultConfig
cfg = DefaultConfig(); cfg.import_dict(dict(densenet_blocks=5, growth_rate=32, size_0d_unit=1024, num_1d_units=4, size_1d_unit=16, num_2d_units=4, size_2d_unit=16), strict=False)
from models.encoder import Encoder
from models.decoder import Decoder
CONF = [(0, 1024)] + [(1, 16)] * 4 + [(2, 16)] * 4
enc = Encoder(sum(d for d, _ in CONF), sum((d + 1) * k for d, k in CONF), CONF); dec = Decoder(sum((d + 1) * k for d, k in CONF)); dec.bottleneck_shape = (1, 4)
ck = torch.load(f"{R}/benchdata/sted_weights/206865.pt", map_location="cpu", weights_only=False)
print(enc.load_state_dict(ck["encoder"]), dec.load_state_dict(ck["decoder"]))
f = h5py.File(f"{R}/train/mpii_twoeye_256x64.h5", "r"); x = f["p00"]["pixels"][:4]
def prep(x):
    y = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb); y[:, :, 0] = cv2.equalizeHist(y[:, :, 0]); return (cv2.cvtColor(y, cv2.COLOR_YCrCb2RGB).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
a = torch.from_numpy(np.stack([prep(i) for i in x]))
pl, em = enc(a); out = dec(em); print("in", tuple(a.shape), "out", tuple(out.shape), "gaze labels", tuple(pl[-1].shape))
loss = torch.nn.functional.l1_loss(out, a); loss.backward(); print("zero-shot reconstruction L1 (before fine-tuning):", round(loss.item(), 4))

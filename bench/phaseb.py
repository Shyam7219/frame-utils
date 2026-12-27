"""Phase B: public ST-ED inside OUR pipeline vs Locked Gaze (v1, raw), scored on our recordings with the scorecard.

Same tracking (LG face+landmarks), same gating/fades, same scorecard; only ③④ differ:
  - LG v1     : two-eye patch encoder/decoder (Locked Gaze)
  - ST-ED raw : public ST-ED on a 128x128 normalised face; eye regions pasted back (+ colour match, since ST-ED
                was trained on histogram-equalised faces)
"""
import sys, os, json, glob, math, types
import numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "versions")); sys.path.insert(0, HERE)
import ev1
import gaze_bench as GB          # loads ST-ED encoder/decoder (CPU)
import boost

FACE3D = ev1.ANCHORS  # identical to faze sfm points 0..12; face centre = (0, 30, 0)
FACE_CENTRE = np.array([0., 30., 0.])


class STEDPipeline(ev1.Pipeline):
    def _process(self, frame):
        if self.size != frame.shape[:2]:
            self.reset(); self.size = frame.shape[:2]
        H_, W_ = frame.shape[:2]
        if not self.tracking:
            box = self.detect(frame)
            if box is None: raise ev1.Bypass("no_face")
            crop = ev1.square(box, .2)
        else:
            x0, y0 = self.prev.min(0); x1, y1 = self.prev.max(0); h = (y1 - y0) * 1.2
            crop = ev1.square((x0, max(y1 - h, 0), x1 - x0, h), .3)
        if crop is None or crop[2] < 2 or crop[2] > 8192:
            self.tracking = False; raise ev1.Bypass("invalid_face_box")
        cx, cy, cw, ch = crop
        rx0, ry0, rx1, ry1 = max(cx, 0), max(cy, 0), min(cx + cw, W_), min(cy + ch, H_)
        if rx1 <= rx0 or ry1 <= ry0:
            self.tracking = False; raise ev1.Bypass("face_outside_frame")
        face = np.zeros((ch, cw, 3), np.uint8); face[ry0 - cy:ry1 - cy, rx0 - cx:rx1 - cx] = frame[ry0:ry1, rx0:rx1]
        inp, t = ev1.letterbox(face, 160, 160)
        kpts, conf = self.models.landmarks(cv2.cvtColor(inp.astype(np.float32), cv2.COLOR_BGR2GRAY))
        pts = np.stack([(kpts[:68] - t[1]) / t[0] + cx, (kpts[68:] - t[3]) / t[2] + cy], 1).astype(np.float32)
        cmean = float(conf.mean()); pts = self.filter(pts)
        self.tracking = cmean >= .15
        if self.tracking: self.prev = pts
        if cmean <= .15: raise ev1.Bypass("landmark_confidence")
        try:
            _, head, depth = ev1.geometry(pts, W_, H_)
        except ev1.Bypass:
            self.tracking = False; self.filter = ev1.OneEuro(); raise
        ec = conf[ev1.EYE_IDX]
        visible = ec.min() >= .1 and ec.mean() >= .2 and abs(head[0]) <= math.radians(self.prof["head_pitch_max"]) and abs(head[1]) < math.radians(self.prof["head_yaw_max"]) and depth < 1500
        if visible == self.visible: self.vcount = min(self.vcount + 1, 5)
        elif self.vcount < 1: self.visible, self.vcount = visible, 5
        else: self.vcount -= 1
        if not self.visible or int(pts[:, 1].min()) < 0: raise ev1.Bypass("eyes_or_head_out_of_range")
        # ---- head pose (same PnP as the app) -> ST-ED face normalisation (focal 500, distance 600, 128x128)
        f = (W_ / 2.) / math.tan(40 * math.pi / 180); K = np.array([[f, 0, W_ / 2.], [0, f, H_ / 2.], [0, 0, 1.]])
        ok, rvec, tvec = cv2.solvePnP(FACE3D, pts[ev1.POSE_IDX].astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok: raise ev1.Bypass("pnp")
        Rh, _ = cv2.Rodrigues(rvec); g_o = Rh @ FACE_CENTRE + tvec.reshape(3)
        dist = np.linalg.norm(g_o); fwd = g_o / dist; down = np.cross(fwd, Rh[:, 0]); down /= np.linalg.norm(down)
        right = np.cross(down, fwd); right /= np.linalg.norm(right); R = np.stack([right, down, fwd])
        C = np.array([[500, 0, 64], [0, 500, 64], [0, 0, 1.]]); Wf = C @ np.diag([1, 1, 600 / dist]) @ R @ np.linalg.inv(K)
        rgb = frame[:, :, ::-1]; face128 = cv2.warpPerspective(np.ascontiguousarray(rgb), Wf, (128, 128))
        # ---- same gaze-control logic as the app (fades for blinks / big angles), on ST-ED's own gaze estimate
        with torch.no_grad():
            pls, embs = GB.st_enc(GB.sted_pre(face128))
        est = pls[-1][0].numpy(); labels = np.zeros(12, np.float32); labels[10:12] = est
        goal = self.features.target(labels, pts, head)
        with torch.no_grad():
            tt = torch.tensor([goal], dtype=torch.float32); embs = list(embs)
            embs[-1] = GB.rot2d(tt) @ (GB.rot2d(pls[-1], True) @ embs[-1])
            out = ((GB.st_dec(embs)[0].clamp(-1, 1).numpy().transpose(1, 2, 0) + 1) * 127.5)
        # colour match (ST-ED outputs histogram-equalised colours)
        out = (out - out.mean((0, 1))) / (out.std((0, 1)) + 1e-6) * face128.std((0, 1)) + face128.mean((0, 1))
        out = np.clip(out, 0, 255).astype(np.uint8)
        mask = np.zeros((128, 128), np.float32)
        pe = cv2.projectPoints(FACE3D[9:13], rvec, tvec, K, None)[0].reshape(-1, 2)
        for a, b in ((0, 1), (2, 3)):
            p = cv2.perspectiveTransform(pe[[a, b]][None].astype(np.float64), Wf)[0]; c = p.mean(0); w = np.linalg.norm(p[0] - p[1])
            cv2.ellipse(mask, (int(c[0]), int(c[1])), (int(w * .75), int(w * .42)), math.degrees(math.atan2(*(p[1] - p[0])[::-1])), 0, 360, 1., -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
        Winv = np.linalg.inv(Wf)
        warped = cv2.warpPerspective(out[:, :, ::-1].astype(np.float32), Winv, (W_, H_))
        a = cv2.warpPerspective(mask, Winv, (W_, H_))[..., None]
        return (frame * (1 - a) + warped * a).astype(np.uint8)


STED_MOD = types.SimpleNamespace(Pipeline=STEDPipeline, time=ev1.time)

if __name__ == "__main__":
    m = ev1.Models(); R = {}
    for rec in ("rec1", "rec3", "recwin"):
        boost.FILES = sorted(glob.glob(os.path.join(ROOT, "testset", rec, "*.jpg"))); boost.TS = json.load(open(os.path.join(ROOT, "testset", rec, "timestamps.json")))
        lg = boost.evaluate(ev1, dict(polish=False), m, m); st = boost.evaluate(STED_MOD, dict(polish=False), m, m)
        R[rec] = dict(lg_v1=lg, sted=st, sted_vs_lg_score=boost.score(st, lg), sted_fails_vs_lg=boost.passes(st, lg))
        print(f"[{rec}] LG v1 : {boost.fmt(lg)}\n[{rec}] ST-ED : {boost.fmt(st)}\n[{rec}] ST-ED vs LG score={R[rec]['sted_vs_lg_score']:.3f} (1.0 = equal, lower = ST-ED better) worse-on={R[rec]['sted_fails_vs_lg']}", flush=True)
    json.dump(R, open(os.path.join(HERE, "phaseb_results.json"), "w"), indent=1)

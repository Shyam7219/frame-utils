# R11 data plan: paired gaze data for the EyeLock redirector (19 Dec 2026)

Scope: read-only inventory, a web search for datasets, a look at synthetic options, a recording protocol and a ranked plan.
Nothing was trained and no repo file was edited.

## 1. Inventory: what we have locally

| Source | People | Frames | Paired? | Notes |
|---|---|---|---|---|
| `data_raw/mydots_mac` | 1 (Shyam) | 543 (camera-look ~70) | near-pairs: dot frames plus a camera-look block every 8 targets | 1280x720, screen 28.6x17.9 cm, camera 0.8 cm above the screen |
| `data_raw/mydots_mac_2` | 1 | 1,296 (camera-look ~157) | same | same rig |
| `logs/lp_src_upload/lp_src.npz` | 1 | 1,825 crops of 512 px (ses0=543, ses1=1282), 227 `cam` frames | target `ty` = gaze (0,0) at the same head pose | gaze pitch −24°..0°, yaw −20°..+25°. Head column range is −22°..+48°, which looks suspicious (check the axis/sign convention) |
| `data_raw/columbia` | 56 | 5,880 | **TRUE pairs**: 5 head poses x 21 gaze directions, including (0,0) = looking into the camera, with a chin rest | camera ~2.16 m away; `check_report.json` shows yaw sign variant `+1-1` is correct (8.65° median) |
| `data_raw/eott` | 30 | 72,042 | near-pairs only (same session) | eye strips 256x64; webcam |
| `data_raw/tabletgaze_clean` | 51 | 41,443 (cleaned from ~83k, corr 0.90–0.96 after bias fix) | near-pairs only | tablet camera |
| `data_raw/gi4e` | ~100 | ~11 each, tiny | no | low value |
| `data_raw/saccadejs` (+ `kaggle_sj_2`) | many | 1,976 raw files, 14 npz shards | near-pairs (video) | webcam |
| `data_raw/MPIIFaceGaze`, `MPIIFaceGaze_supplementary.h5` | – | **0 bytes, download failed** | – | needs re-download |
| UnityEyes | – | `unityeyes.done` marker only, no images present | – | – |

**Lighting and geometry of our own recordings** (checked on frame `mydots_mac_2/000300.jpg`):
- Whole-frame luminance is ~142, but that is misleading. The only light is an overhead ceiling tube, and there is a bright window/curtain behind the user.
- So the brow ridge **shadows the eye sockets**. The iris and sclera have low contrast, and the eyelids droop because he is looking down at the screen. Auto-exposure is driven by the backlight.
- The face is ~300 px wide in the 1280 frame, so the eye is only ~50–60 px wide. Usable, but marginal for LivePortrait (LP).
- These two factors (dark eye region, small eyes) explain why only 294/1,598 LP pairs passed.

**Recorder issues** (`train/record_dots.py`, read only):
1. The window background is black, so the screen gives no fill light to the face. A white or light-gray background would act as a soft key light.
2. Camera-look targets come once every 8 dots (hard-coded `range(0, len(targets), 8)`), so only ~12% of frames are camera frames. A screen frame and its nearest camera frame can be up to ~8 x hold seconds apart, which means head drift.
3. There is no blink, face or exposure check at record time. A 0.7 s settle is the only filter.
4. `tick` runs every 66 ms against a 30 fps camera, so some frames are duplicates. This is harmless.
5. Exposure/white-balance are not locked. AVFoundation cannot lock them from OpenCV, so fix this with lighting instead.

## 2. Public datasets usable for redirection (paired or near-paired)

| Rank | Dataset | Pairing quality | Size | Licence | How to get |
|---|---|---|---|---|---|
| 1 | **Columbia Gaze** (already local) | exact: the (0,0) camera gaze exists for every head pose, so ~56 x 5 x 20 ≈ **5,600 exact screen→camera pairs** | 56 people | academic/non-commercial research | already in `data_raw/columbia` |
| 2 | **ETH-XGaze** | strong: same subject, same camera, same illumination, many gaze targets. Head is near-static per camera, and the frontal camera gives near-camera gaze. This is the standard for STED, GazeNeRF and RTGaze (2025) | 110 people (80 labelled train), >1M images, 18 cams, 16 lighting conditions | CC BY-NC-SA 4.0 (code). Dataset terms: verify on the form page | request form at ait.ethz.ch/projects/2020/ETH-XGaze. The preprocessed 224/448 face-patch versions are much smaller than raw. We already have `eth_xgaze_resnet18.onnx` |
| 3 | **MPIIFaceGaze** | near-pairs: laptop webcam in daily life, so it is the closest to our domain | 15 people x 3,000 | CC BY-NC-SA 4.0 (verify) | MPI-INF download page. Our local copy is 0 bytes, so re-download |
| 4 | **EVE** (ETH 2020) | near-pairs from video, webcam plus 3 cams, real screen content | 54 people | CC BY-NC-SA (verify) | ait.ethz.ch EVE form |
| 5 | **GazeGene** (CVPR 2025, MetaHuman synthetic) | synthetic. 3D eyeball labels make controlled pairs possible | >1M images | CC BY-NC-SA 4.0 + extra terms | phi-ai.buaa.edu.cn/project/GazeGene (the site timed out during this check) |
| 6 | EMDD (2025, Springer) | built from Columbia, so nothing new | – | – | skip |
| 7 | GazeCapture | weak: phone, no head-pose control | 1,450 people | research-only custom licence | gazecapture.csail.mit.edu |
| 8 | VRGaze / GazeShift (Mar 2026) | near-eye IR. Wrong domain | 68 people, 2.1M | unclear | github.com/gazeshift3/gazeshift (skip) |
| – | NVGaze | near-eye IR synthetic and real. Wrong domain | – | NVIDIA terms | skip |

I found no new paired webcam redirection dataset from 2025–2026. The field still pairs from ETH-XGaze and Columbia.

Two findings matter for the target definition:
- **Natural paired data works.** Intel's eye-contact paper (arXiv 1906.05378) recorded users who alternated between looking at the camera and at display points, the same idea as our recorder. They combined it with synthetic data and a warping (flow) model, and it ran on CPU in real time.
- **Perceived eye contact is best slightly below the lens** (arXiv 2404.17104). Our green camera dot sits at y=6 px, about 0.8 cm under the lens, so the target is already right. Don't move it up.

## 3. Synthetic data: is synthetic→real viable?

- **UnityEyes** (Cambridge): eye-region renders only, which is exactly our input type. Gaze, head pose and lighting are fully controllable. Exact pairs are possible: render the same seed and camera with eye gaze → (0,0). Research/non-commercial.
  - Viability: **good for pretraining a warp-field/flow redirector**, as in DeepWarp and Intel 2019. A flow model moves real pixels, so the texture gap mostly disappears and only the geometry has to transfer.
  - It is **poor for a pixel generator**, which would learn synthetic texture.
  - Note that the local `unityeyes.done` marker has no images; re-generate with the Windows/Linux app.
- **GazeGene / MetaHuman (UE5)**: photoreal full faces, and the eyeball can be rotated with everything else frozen, which gives perfect pairs including eyelid motion.
  - Rendering our own needs UE5 + MetaHuman (free for Unreal-rendered output) and a GPU box. Expect 1–2 days of setup.
- **Blender + FLAME/3DMM eye rig**: cheaper, but the eyelid/eyeball coupling looks uncanny. Lowest priority.
- **Verdict:** use a two-stage approach.
  1. Pretrain on synthetic exact pairs plus Columbia/ETH-XGaze real pairs.
  2. Fine-tune on Shyam's own pairs.

  Synthetic data alone will not close the gap from 6.98° to 3.45°. Personal real pairs plus warping is what closes it.

## 4. Recording protocol (12–15 min) to maximise paired yield

**Setup (2 min, done once):**
- Turn **off** the ceiling tube, or add a light in front. Put a desk lamp or phone light **behind the laptop, aimed at the face, slightly above eye level, diffused** (bounce it off a wall or white paper).
- Close the curtain behind you, so the face is brighter than the background.
- Screen brightness 100%.
- Sit **45 cm** away (face ~400 px wide, eye ~75 px). Laptop camera at eye level or slightly below (raise the laptop on books) so the eyelids don't droop.
- Before starting, check that the iris is clearly visible in Photo Booth.

**Blocks** (each run of the command below takes ~3.6 min: 120 dots + 15 camera targets at 1.6 s):

| Block | Out dir | Condition |
|---|---|---|
| A | `mydots_mac_3a` | 45 cm, head still and natural, main lamp |
| B | `mydots_mac_3b` | 45 cm, **slow head motion**: every ~10 dots change head pose (left 10°, right 10°, up, down, tilt), then hold still while the eyes follow the dot |
| C | `mydots_mac_3c` | **60 cm** (real call distance), main lamp |
| D (optional) | `mydots_mac_3d` | different light (ceiling + lamp, or daylight) for robustness |

- **Blinks:** blink freely **only when the dot jumps**. The 0.7 s settle skips that time. Offline, drop frames whose eye-aspect-ratio is < 0.6 x the per-target median (MediaPipe).
- **Pairing offline:** for each dot frame, take the camera-look frame from the **same block** with the smallest head-pose difference (< 2–3°) and time gap < 15 s. Drop anything else.

**Exact commands** (Mac, same screen values used before; run from the repo root):
```
.venv/bin/python train/record_dots.py --camera 0 --out data_raw/mydots_mac_3a --screen-w-cm 28.6 --screen-h-cm 17.9 --camera-above-cm 0.8 --points 120 --hold 1.6
.venv/bin/python train/record_dots.py --camera 0 --out data_raw/mydots_mac_3b --screen-w-cm 28.6 --screen-h-cm 17.9 --camera-above-cm 0.8 --points 120 --hold 1.6
.venv/bin/python train/record_dots.py --camera 0 --out data_raw/mydots_mac_3c --screen-w-cm 28.6 --screen-h-cm 17.9 --camera-above-cm 0.8 --points 120 --hold 1.6
```
- SPACE starts, ESC quits. Expect ~13 frames per target, so ~1,750 frames per block, of which ~195 are camera-look.
- With 3–4 blocks that is ~5–7k frames and ~600–800 camera frames. At a ≥50% LP yield (the lighting fix), expect **≥2,500 good pairs**, versus 294 today.

**Recommended recorder patch** (for whoever owns the code; not done here):
- Add `--cam-every 3`, replacing the hard-coded 8. This gives more camera frames close in time to each dot.
- Add a `--bg gray` option (e.g. `#c8c8c8` background, dark dot) so the screen lights the face.
- Optionally add a live face-size and eye-luminance warning.
- Together these roughly triple the usable pairs per minute.

## 5. Ranked data plan

1. **Re-record Shyam** with the protocol above (front light, 45/60 cm, head-motion block). Highest value: it fixes the LP teacher yield and the personal domain. Cost: 15 min.
2. **Use Columbia exact pairs now** (local, ~5.6k pairs, 56 people) for redirector pretraining and evaluation. Fix the yaw sign with `+1-1`. Cost: zero download.
3. **Request ETH-XGaze** (form, CC BY-NC-SA): the largest source of same-subject/camera/light pairs, and it adds lighting diversity. Fill in the form today, because approval can take days.
4. **Re-download MPIIFaceGaze** (local copy is 0 bytes) and optionally EVE, for webcam-domain near-pairs and the gaze-estimator critic.
5. **Synthetic exact pairs:** UnityEyes eye patches (quick) to pretrain a flow/warp head. GazeGene or own MetaHuman renders only if steps 1–4 plateau.
6. Use EOTT, TabletGaze and SaccadeJS only as gaze-estimator/critic training. As redirection pairs they are near-pairs only.
7. Skip GazeCapture, VRGaze, NVGaze and EMDD.

Sources: [ETH-XGaze GitHub](https://github.com/xucong-zhang/ETH-XGaze), [ETH-XGaze arXiv](https://arxiv.org/abs/2007.15837), [GazeGene](https://phi-ai.buaa.edu.cn/project/GazeGene/index.htm), [GazeShift/VRGaze 2026](https://arxiv.org/abs/2603.07832), [Intel eye contact correction 1906.05378](https://arxiv.org/abs/1906.05378v2), [Perceived eye contact 2404.17104](https://arxiv.org/html/2404.17104v1), [RTGaze 2025](https://arxiv.org/pdf/2511.11289), [EMDD](https://link.springer.com/article/10.1007/s44267-025-00103-z), [UnityEyes](https://www.cl.cam.ac.uk/research/rainbow/projects/unityeyes/tutorial.html), [NVGaze](https://sites.google.com/nvidia.com/nvgaze), [GazeCapture](https://github.com/saswat0/GazeCapture), [CelebAGaze 2008.03834](https://www.arxiv.org/pdf/2008.03834)

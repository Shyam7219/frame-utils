# R11: Mathematician's report: geometric eye-contact correction ("GeoWarp")

Role: applied mathematician / CV geometer. Scope: a first-principles method to design, with no
training run. Numbers marked (est) are engineering estimates to measure, not measured values.

Reference setup used for every number below: MacBook camera at 1280x720, fx ~ 1000 px,
user at Z ~ 550 mm.

| quantity | mm | px at Z=550 |
|---|---|---|
| iris (limbus) radius r_i | 5.9 | 10.7 |
| rotation arm, eyeball rotation centre E to apparent iris centre, r_rot | 10.4 | 18.9 |
| globe radius R_e (sclera sphere) | 12.0 | 21.8 |
| **iris-centre shift per degree of eye rotation** | 0.18 | **0.33 px/deg** |

**The key fact behind the error budget: 1 px of iris-centre error is about 3 degrees of gaze error.**
Each eye is about 20 px wide, so the whole problem is a sub-pixel problem. Our 7 deg is about
2 px of mis-placement. Locked Gaze's 3.45 deg is about 1 px, and part of that is the judge's own
noise floor (section 7).

---

## 0. Three insights that drive the design

1. **The target needs no gaze estimate.** When the visual axis passes through the camera centre,
   the eyeball rotation centre E, the iris centre and the camera all lie on one ray. So
   *the target iris centre projects onto the image of the eyeball centre p_E*, shifted only by
   the per-user kappa offset:

   `c* = p_E + rho_rot * kappa_img`

   You do not need metric depth, head-pose angles or screen geometry to know where the iris must
   end up. You only need p_E (a point fixed to the face) and kappa (a per-user constant). The
   current gaze is needed only to know *where the iris is now*, which is a direct image
   measurement.

2. **Filter in face coordinates, render in image coordinates.** Everything rigid with the head
   (p_E, kappa, iris radius, lid shape) is stored in an eye-local frame and heavily smoothed
   there. Each frame it is re-anchored with a sub-pixel, zero-lag rigid transform from KLT
   tracking of skin texture around the eye. Head motion then moves the edit exactly with the
   face, and landmark jitter never reaches the output. This removes the "shake when the head
   moves".

3. **Move real pixels; only paint what is truly hidden.** A backward warp built from a sphere
   (sclera), a planar disc (iris) and a lid skin map moves live pixels. If the lids move with
   the eye as the anatomy says (upper lid about 0.9:1), the iris area that becomes visible is
   tiny. What needs painting is about a 3-7 px sclera band above the lower lid, which is easy
   to fill. The calibration snapshots looked like stickers because they replaced most of the
   eye. Here the atlas fills under about 10% of the eye area, in eye-fixed coordinates,
   relit every frame.

Prior art to read before building, since this is nearly the same pipeline:
- **GazeDirector** (Wood, Baltrusaitis, Morency, Robinson, Bulling, Eurographics 2018): fits a
  3D eye-region model, then warps with model-derived flow plus eyelid motion. It reports
  real-time video results.
- DeepWarp (Ganin et al. 2016) and "Learning to look up" (Kononenko & Lempitsky 2015): warp
  fields for gaze, CPU real-time.
- Swirski & Dodgson 2013: fitting the eyeball centre from limbus ellipses.
- Daugman rubber-sheet iris normalisation.
- One-Euro filter (Casiez et al. 2012).
- Lid-eye coordination (Becker & Fuchs 1988): the upper lid follows vertical gaze roughly 1:1.
- Cone of direct gaze (Gamer & Hecht 2007): observers accept about +/-4-5 deg as "looking at
  me".

---

## 1. Frames and projection

- Camera: pinhole K = [[f,0,cx],[0,f,cy],[0,0,1]], with π(X) = (f X/Z + cx, f Y/Z + cy).
  A per-model FOV table is enough. An error δf/f shifts the target direction of an off-centre
  face by about (δf/f)·θ_off: 10% at 10 deg off-axis is about 1 deg.
- Head pose (R_h, t_h): solvePnP (ITERATIVE, warm-started) on about 30 rigid FaceMesh points
  (nose bridge, canthi, temples). It is used only for second-order terms: the depth offset of
  E and the kappa axes. **Do not filter it and then anchor the eye to it** (see section 5).
- Eye-local 2D frame per eye, per frame: origin m = canthi midpoint, x-axis along
  inner→outer canthus, scale s = canthus distance (px).

  `A_t : eye-local → image`, a similarity transform.

  Store all per-user geometry in eye-local units. Weak perspective holds inside the eye (globe
  depth 24 mm against Z = 550 mm, under 0.5% error). Only the eye's centre needs a full
  perspective ray.

Weak-perspective eye model, all in px at the current scale. Let k = f/Z, estimated as
k = r_i,px / r_i,mm. It is used only through ratios, so r_i,mm never needs to be known.

```
rho_i   = k r_i            (iris radius, px)
rho_rot = k r_rot          (per-user ratio rho_rot/rho_i ~ 1.76, calibrated)
rho_s   = k R_e            (sclera sphere, rho_s/rho_i ~ 2.03)
o = (o_x, o_y, o_z), |o|=1, o_z<0 toward camera   (optical axis, camera frame)
iris centre:  c = p_E + rho_rot (o_x, o_y)
limbus ellipse: centre c, semi-major rho_i along  perp(o_xy), semi-minor rho_i |o_z| along o_xy
```

Note: sqrt(10.4² + 5.9²) = 11.96 mm ≈ R_e. **The limbus circle lies on the sclera sphere**,
so the "planar iris disc + sclera sphere" two-surface model is geometrically consistent.

## 2. Per-user calibration (about 15 s)

Protocol:
- (a) 3 s looking straight at a dot under the camera, done at 3 head poses (straight, turned
  left, turned right, about 10 deg). These are the most valuable frames.
- (b) 9-point dot sweep on the built-in screen, about 1 s each.
- (c) Throughout, natural blinks.

Unknowns per eye:
- p_E offset in eye-local coords, δ_E (2), plus a depth term d_E for the parallax under head
  rotation (1, prior 12 mm behind the canthus line)
- rho_rot/rho_i ratio q (1)
- kappa (κ_x, κ_y) (2)
- lid coupling (a_u, b_u, a_l, b_l) (4)
- iris colour atlas, sclera atlas

Fit (Levenberg-Marquardt, scipy, about 200 frames, under 1 s). For every frame j with a known
target T_j (dot position in camera coordinates from the screen geometry; the camera itself is
T = 0):

```
E_j      = backproject(p_E,j) at depth Z_j          (Z_j from iris size; only direction matters)
v_j      = (T_j - E_j)/|T_j - E_j|                  visual axis
o_j      = R_kappa^T v_j                            optical axis
c_pred_j = p_E,j + q rho_i,j (o_j,x, o_j,y)
p_E,j    = A_j(δ_E) + k_j d_E (R_h,j e_z)_xy        (eye-local anchor + rotation parallax)
min Σ_j ρ_Huber(|c_obs_j - c_pred_j|²) + priors(q~1.76±0.1, κ~(±5°,0)±3°, d_E~12±2mm)
```

- Kappa sign convention: it comes out of the fit. Population values put the pupil about 4-5 deg
  temporal of the visual axis, with the vertical part about +/-2 deg. Do not hard-code a sign.
- If only the "look at camera" frames are available, they give c* directly:
  `c*_eye-local = mean(A_j^{-1}(c_obs_j))`. That alone gives the 0-deg target at the
  calibrated head pose. The sweep is needed only for q (warp magnitude) and the lid coupling.
- No-calibration fallback: q = 1.76, d_E = 12 mm, δ_E = (0, +0.02 s), κ = population.
  Expect about 1.5-2.5 deg worse (section 7).

Lid coupling, fitted on the sweep: let h_u and h_l be the upper and lower lid apex heights
above and below the canthus line, in eye-local units, and φ the eye pitch.

```
h_u = a_u + b_u φ,   b_u ≈ 0.8–1.0 · (rho_s/s)    (upper lid ~1:1 with pitch)
h_l = a_l + b_l φ,   b_l ≈ 0.2–0.4 · (rho_s/s)
```

Atlases, built during calibration (texture only, never pasted as a whole):
- **Sclera atlas** S(θ, ψ): equirectangular, 128x64, ±60 deg, in eye-fixed spherical
  coordinates. For each fissure pixel q, compute n = sphere normal (section 4), rotate it to
  eye-fixed coordinates n_eye = R_eye^T n, and accumulate. Weight
  w = (-n_z) · dist_to_lid · sharpness. Store the weighted median after per-frame gain
  normalisation.
- **Iris atlas** I(r̃, ψ): Daugman rubber sheet, 32x256, with r̃ = (r - r_pupil)/(r_iris - r_pupil),
  taken from the "look at camera" frames where the iris is most visible. It absorbs pupil-size
  changes.

## 3. Sub-pixel limbus tracking (the dominant error term)

FaceMesh iris points (468-477) jitter about 0.5-1 px (est), which is 1.5-3 deg. That jitter is
the shake. Refine every frame:

1. Initialise c0 from FaceMesh iris centre, or from the previous frame plus KLT motion.
2. Cast N = 48 rays at angles ψ_k. **Keep only rays whose limbus point is at least 1.5 px
   inside the current lid curves.** In practice these are the lateral arcs, roughly
   ±60 deg around horizontal.
3. Along each ray, sample the luma from a Gaussian-blurred (σ = 0.8) crop at
   r ∈ [0.6, 1.5]·rho_i, step 0.25 px, bilinear. Take g = dI/dr. Take the maximum positive edge
   (dark iris to bright sclera). Refine with a parabola:

   `δ = (g₋ − g₊) / (2(g₋ − 2g₀ + g₊))`

   Reject points whose |g| is below 0.4 of the median.
4. **Model-constrained fit with 2 DoF, not a free 5-DoF ellipse.** The unknown is c (2D).
   The shape is tied to the geometry: o_xy = (c − p_E)/rho_rot, o_z = −sqrt(1 − |o_xy|²),
   and rho_i is filtered per user. Residual per edge point e_k:

   `r_k = rho_i (|E(c)^{-1}(e_k − c)| − 1)`

   E(c) is the 2x2 ellipse matrix from section 1. Solve with Gauss-Newton, 3-4 iterations
   with Huber weights, starting from c0.

   - Optional 3rd DoF: the binocular constraint. Fit both eyes jointly with gaze target
     (x, y) on the screen plane. This gives a √2 noise reduction and rejects one-eye
     failures. Use it when vergence is reliable.
5. Precision: a single edge gives about 0.15 px (est); 20-30 edges give a centre σ of about
   0.1-0.2 px (lids and lashes bias it). That is **0.3-0.6 deg** against 1.5-3 deg for raw
   FaceMesh.

## 4. The warp (backward, dense, per eye crop of about 96x64)

### 4.1 Rotation

```
o   = from measured c (§3)                       (current optical axis)
o*  = R_kappa^T · normalize(−E_cam)  ≡  "iris centre projects to c* = p_E + rho_rot κ_img"
o_α = slerp(o, o*, α)                            α = strength(t) ∈ [0,1] (§6 gating)
R_Δ = Rodrigues(axis = o × o_α / |o × o_α|, angle = acos(o·o_α))   (Listing: no torsion)
c_α = p_E + rho_rot (o_α,x, o_α,y)
```

### 4.2 Field for an output pixel q, in priority order

**(a) Iris disc.** This is an affine map, since a plane under weak perspective is affine.
Basis of the source disc: e1 = normalize(o × ŷ_head), e2 = o × e1. The target basis is the same
basis rotated by R_Δ, which prevents iris spin. The projected basis matrices are:

```
M  = rho_i [ (e1)_xy  (e2)_xy ],      M* = rho_i [ (R_Δe1)_xy  (R_Δe2)_xy ]
if |M*^{-1}(q − c_α)| ≤ 1 + 1/rho_i:
    s = c + M M*^{-1} (q − c_α)
```

**(b) Sclera sphere.**

```
u = (q − p_E)/rho_s; if |u| < 1:
n  = (u_x, u_y, −sqrt(1 − |u|²))
n_s = R_Δ^T n
if n_s,z < −0.15:  s = p_E + rho_s (n_s,x, n_s,y)       else → disoccluded (back-facing)
```

**(c) Upper-lid skin** (output q above the new upper margin, in eye-local coordinates x, y,
x ∈ [−1, 1]). Use the margin curve y_u(x) = h_u(1 − x²)(1 + σx), with σ the asymmetry
fitted per user.

```
h_u* = h_u + b_u (φ_α − φ)          (delta form: keeps the live expression)
Y(x) = y_u(x) + H_u,   H_u ≈ 1.2 × eye height (up to crease/brow; taper)
y_s  = Y − (Y − y)·(Y − y_u(x))/(Y − y_u*(x))   for y ∈ [y_u*(x), Y]
```

The lower lid works the same way, mirrored, with b_l. Below the new upper margin and above
the new lower margin, (a) or (b) applies. The lashes and margin ride with the skin map, so
they are always live pixels.

**(d) Validity.** s is valid if it lies inside the *source* fissure eroded by 1 px, is
front-facing, and, if it came from (b), lies outside the source iris ellipse. The last
condition protects against the small model error at the limbus. Invalid pixels go to the fill
in 4.3.

### 4.3 Disocclusion fill (only the invalid pixels)

For each invalid output pixel, take its eye-fixed sphere coordinates n_eye = R_eye,α^T n:
- Sclera: sample S(n_eye).
- Iris: sample I(r̃, ψ) with the live pupil radius.

**Relight per frame.** Per channel, fit an affine map (a, b) by ridge least squares on pixels
that are valid in both the live eye and the atlas. Add Gaussian noise matched to the live
high-pass residual std. Blur to the live sharpness: σ_blur from the gradient-energy ratio of
the live iris against the atlas. Feather 1.5 px.

Fallback with no atlas: for sclera, extrapolate the colour along the vertical gradient from
the valid band. For iris, use I(r, ψ) ← I(r, ψ + π), the radial mirror from the visible half.

### 4.4 Catchlight (optional v1.1)

The specular glint sits on the cornea, whose centre is d_c ≈ 5.3 mm in front of E. When the eye
rotates, the glint moves about d_c/r_rot ≈ 0.5 times as far as the iris centre.

1. Detect the glint as a blob 3σ above the iris median, at most 3 px across.
2. Remove it from the source crop with a 2-px biharmonic inpaint.
3. Re-stamp it at g + 0.5·(c_α − c) with its original pixels.

A glint that moves 1:1 with the iris is subtly wrong. Most viewers will not notice, so skip
this in v1.

### 4.5 Composite

Apply `cv2.remap(crop, s_x, s_y, INTER_CUBIC)` and overwrite the invalid pixels with the fill.
Blend with the original using a mask equal to the union of the eye regions, feathered 2 px. The
field is the identity at the mask border (the skin map tapers to 0 at the canthi and at Y,
and the sphere field is near identity at its silhouette), so there is no seam.

### 4.6 How far a pure warp can go

| Δ (deg) | iris shift px | iris stretch 1/cos | sclera band to fill above lower lid, px (b_l = 0.3) | upper-lid skin compression | verdict |
|---|---|---|---|---|---|
| 10 | 3.3 | 1.015 | 2.7 | ~15% | pure warp, invisible |
| 15 | 4.9 | 1.035 | 4.0 | ~25% | pure warp + sclera fill |
| 20 | 6.5 | 1.064 | 5.3 | ~35% | warp + fill; lid fold starts to look flat |
| 25 | 8.0 | 1.10 | 6.7 | ~45% | needs the learned residual on the lid fold |
| ≥30 | 9.5 | 1.15 | 8.0 | >50% | partial correction only (α ≤ 25/Δ) |

- Iris disocclusion is about (1 − b_u)·Δ·rho_s, under 1 px at 20 deg, because the lid moves
  with the eye. **This is why the lid model is not optional.**
- Without the lid model:
  - the top 30-40% of the iris would need to be painted (the sticker look);
  - the judge would still read "looking down" from the lowered lid. Gaze CNNs use lid shape
    heavily for pitch. This is likely part of our current 7 deg.
- The **binding limit is the lid skin fold, not the iris**: about 15 deg for a pure warp and
  about 25 deg with a learned lid residual.
- The user's 5-25 deg range falls in the warp + fill + small-net regime.

## 5. Temporal stabilisation

Shake has two sources. Output iris position = c_α + (c_true − c_est), so any jitter in c_est
or in p_E appears 1:1 in the output.

**(1) Rigid anchor from KLT, fused with landmarks (zero lag, sub-pixel).**
- Track about 20 Shi-Tomasi corners on the skin ring around each eye (brow, nasal bridge,
  upper cheek; exclude the fissure) with pyramidal LK, about 0.05 px precision.
- Fit a similarity transform ΔA_t with RANSAC.
- Run a complementary filter on the eye-local anchor A_t:

  ```
  A_t^pred = ΔA_t ∘ A_{t−1}
  A_t      = A_t^pred ⊕ γ·(A_t^landmark ⊖ A_t^pred),   γ = 0.05–0.1
  ```

  KLT supplies the high frequencies and the landmarks remove drift. Re-seed the corners every
  30 frames or when fewer than 8 inliers remain.

**(2) Per-user rigid quantities in the eye-local frame:** δ_E, κ, q, rho_i/s, and the lid
offsets a_u, a_l. They are constants from calibration. Optionally adapt them online with an
EMA τ ≈ 60 s. Heavy smoothing here causes no lag, because these quantities do not move when
the head moves.

**(3) Gaze (c in eye-local coordinates): One-Euro filter with a saccade bypass.**

```
T_e = frame period; τ(fc) = 1/(2π fc); α(fc) = 1/(1 + τ/T_e)
ẋ̂_t = α(d_c)·(x_t − x̂_{t−1})/T_e + (1 − α(d_c))·ẋ̂_{t−1}       d_c = 1 Hz
fc  = f_min + β|ẋ̂_t|,  f_min = 1.0 Hz, β ≈ 0.02 per (eye-local units/s) — tune on recordings
x̂_t = α(fc)·x_t + (1 − α(fc))·x̂_{t−1}
saccade: if raw speed > 40 deg/s (> 13 px/s·k-scaled), set x̂_t = x_t (no lag through saccade)
```

Alternative: a per-eye constant-velocity Kalman filter.
- State [c, ċ], measurement noise R = σ_c² I (σ_c from the fit covariance (JᵀWJ)⁻¹, so
  low-confidence frames are trusted less).
- Process noise Q = q·[[T³/3, T²/2],[T²/2, T]] with q switched ×100 on saccade detection.

**(4) Strength gating α(t), with hysteresis.**
- Full strength when |Δ| ≤ 25 deg. Ramp to 0 by 35 deg (the user is looking away; leave it
  alone).
- Fade to 0 in 2 frames when the fissure height is under 0.35 of the calibrated open height
  (blinks, squints).
- Fade back over 4 frames.
- Fade when fewer than 12 limbus edges were found or the fit residual is above 0.6 px.

Low-pass α itself: first-order filter, τ = 80 ms.

## 6. Per-frame algorithm and cost

Per frame, on an M1 performance core (numpy + OpenCV):

| step | cost (est) |
|---|---|
| FaceMesh + iris (Core ML / ANE) | 3-5 ms (already in the pipeline) |
| KLT, 40 points, 2 eyes, + similarity RANSAC | 0.3 ms |
| solvePnP warm start | 0.1 ms |
| limbus rays (2 × 48 × 36 samples) + Gauss-Newton | 0.2 ms |
| lid curve fit (16 points/eye, LSQ) | 0.05 ms |
| field build, 2 × 96 × 64 px, vectorised closed form | 0.4 ms |
| remap + fill + relight + composite | 0.5 ms |
| **total, geometry only** | **about 1.5 ms + landmarks, about 5-7 ms/frame** |

That leaves about 8-10 ms for a small network (section 8) inside a 15 ms budget.

Implementation skeleton (one file, `geowarp.py`):

```python
for frame:
    lm = facemesh(frame)                              # 478 pts
    A = anchor.update(klt(frame), lm)                 # §5(1)
    for eye in (L, R):
        p_E  = A(user.dE) + parallax(R_h, user.dE_depth)
        c, cov, ok = limbus_fit(frame, c0=A(eye.c_prev_local), p_E, user)   # §3
        c = A(eye.gaze_filter(A.inv(c), cov))          # §5(3), filter in eye-local
        c_star = p_E + user.q*rho_i*kappa_img(user.kappa, A.roll)
        a = gate(...)                                  # §5(4)
        o, o_a = axes(c, c_star, p_E, a)               # §4.1
        sx, sy, valid = build_field(o, o_a, p_E, lids, user)   # §4.2
        out_eye = remap(crop, sx, sy); out_eye[~valid] = fill(...)   # §4.3
        composite(out_eye)
```

## 7. Error budget: where 3.45 deg comes from, and what we can reach

The metric is a frozen gaze judge applied to the *output* frame. The reported error therefore
includes the judge's own error on real eyes:

`err_reported² ≈ floor_judge² + bias² + σ_out²`

**Step 0, which costs nothing: measure floor_judge.** Run the same judge on *uncorrected* frames
where the subject actually looks into the lens. The lab test set should have these. With
ETH-XGaze-class judges, that floor is plausibly 2-3 deg (est). If it is 2.5 deg, Locked Gaze's
true residual is only sqrt(3.45² − 2.5²) ≈ 2.4 deg, and our true residual is about 6.5 deg.

Budget for GeoWarp at 720p, 550 mm, 0.33 px/deg, RSS of independent terms:

| term | mechanism | raw | after this design |
|---|---|---|---|
| source iris centre c_est | FaceMesh jitter / lash bias | 0.5-1 px → 1.7-3.3° | ref 2-DoF fit + One-Euro: 0.15-0.25 px → 0.5-0.8° |
| eyeball centre image p_E | canthus jitter + head-rotation error × 12 mm depth | 0.4-0.6 px → 1.3-2° | KLT anchor + calibrated δ_E: 0.15-0.3 px → 0.5-1.0° |
| kappa | population prior ±2.5° vs per-user fit | 2-2.5° | calibrated: 0.5-0.8° |
| q = r_rot/r_i error (10%) | scales the warp: error ≈ 0.1·Δ for Δ = 15° | 1.5° | calibrated: 0.5° |
| focal length / off-axis | δf/f·θ_off | 0.5-1° | 0.5° |
| lid / appearance cue | judge reads pitch from lid shape | 2-4° if lids are not moved | lid model: 0.5-1° |
| **total residual (RSS)** | | about 4-6° | **about 1.2-1.8°** |
| **as reported by judge (floor 2.5°)** | | | **about 2.8-3.1°** |

- Without calibration (population q, κ, δ_E), the residual is about 2.5-3 deg, or about 3.7 deg
  reported. That is roughly Locked Gaze level, which suggests Locked Gaze is about a
  population-prior geometry quality system.
- The two largest levers are the **source tracking precision** and the **lid cue**. Our 7 deg
  most likely comes from (i) the redirect angle being computed from a noisy, under-estimated
  gaze, giving systematic under-rotation, and (ii) unmoved lids.
- Check before building anything: if the shipped engine runs Locked Gaze's own weights and
  still scores 6.98 against 3.45, the gap is in the *conditioning*: target angle, crop
  alignment, smoothing. Then the c* = p_E + κ target from insight 1 can be fed to the existing
  redirector today as a one-day experiment. Do this before writing the warp.

Ablations to run, one term at a time:
1. Oracle c* from the user's own look-at-camera frame.
2. Oracle c from manual annotation.
3. Lids on/off.

These attribute the error directly.

## 8. Where a small learned network helps most

In priority order:

1. **Limbus/lid refiner (largest gain per FLOP).**
   - Model: a tiny CNN on a 64x96 eye crop (MobileNetV3-small trunk, about 0.2M params)
     producing heatmaps for 32 limbus points + 2×8 lid points, with soft-argmax for sub-pixel
     output.
   - Training data: UnityEyes / synthetic renders plus the EOTT frames, with temporal
     consistency loss on video.
   - Target: σ ≤ 0.1 px. It attacks the dominant term in the budget. Under 1 ms on ANE.
2. **Residual flow + fill head (the "realism" net).**
   - Model: a U-Net of about 0.3-0.5M params, 64x96, ≤ 2 ms on ANE.
   - Inputs: source crop, geometric warp result, geometric flow (2), valid mask, lid/iris
     masks, Δ angles broadcast.
   - Outputs:
     - Δflow, bounded to ±2 px via tanh·2
     - fill mask m ∈ [0, 1]
     - RGB fill (3), used only where m > 0
   - Initialise the last layer to zero, so it starts as exactly GeoWarp.
   - Losses:
     - L1 + LPIPS on paired gaze frames (same person, same session: ETH-XGaze multi-gaze,
       Columbia, our own calibration sweeps)
     - frozen-judge gaze loss toward 0 deg
     - temporal warping loss
     - ‖Δflow‖ TV regulariser
   - It fixes what the sphere/disc/lid model gets wrong: the corneal bulge, the lid-fold
     unfolding beyond 15 deg, lash shadows on the sclera, the glint.
3. **Do not** let a network synthesise the whole eye. That is the source of identity and
   texture drift and of temporal shimmer. Keep the network as a bounded residual on top of
   geometry.

## 9. Failure modes and mitigations

| case | effect | mitigation |
|---|---|---|
| glasses (refraction) | prism shifts the apparent p_E; minification changes rho_i/s by a few % | calibrate while wearing them (it is absorbed into δ_E, q); re-calibrate per pair |
| glasses (glare on lens) | limbus edges lost, fill grabs reflections | edge-count gate → α fade; exclude saturated pixels from rays/relight |
| blink / half-blink | no iris to fit | fissure gate (§5(4)); hold lids at the live position |
| squint / smile (lower lid up) | lid model in delta form keeps the expression; fill band shrinks | none needed |
| head yaw > 30° | nasal half of the far eye occluded by the nose, canthus lost | per-eye gate on landmark visibility; correct the near eye only plus α reduction |
| gaze > 30° away | fold artifacts, intent is to look away | α ramp to 0 at 35° |
| low light / noise | edge σ grows | wider Gaussian, heavier One-Euro f_min, rely on the binocular constraint |
| motion blur | limbus smear | KLT anchor still fine; hold the previous c (local) if fit residual is high |
| seat distance change | k changes | all quantities scale with rho_i (scale-free) |
| external monitor / unknown screen | calibration targets unknown | only the "look at camera" frames are needed for c*; the sweep can be done on the built-in screen once |
| strabismus / anisometropia | per-eye κ differs | per-eye calibration already handles it |
| torsion (head roll) | iris texture rotation | basis tied to ŷ_head; Listing's law gives zero torsion |

## 10. Build order (each step has a test before the next)

1. Measure the judge floor and run the "feed c* to the existing redirector" experiment (1 day).
2. Limbus fit + KLT anchor, with no rendering. Metric: output-free jitter, the std of
   c_local during fixations, which should be < 0.15 px; drift against manual labels.
3. Iris disc + sphere warp, horizontal only (no lids needed). Score on the test set.
4. Lid skin map + sclera fill. Score pitch-only cases.
5. Atlas + relight + glint.
6. Residual net (section 8.2), plus the refiner (section 8.1) if step 2 shows tracking still
   dominates.

Ship rule as in the existing workflow: test on recorded videos, then ship.

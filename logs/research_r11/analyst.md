# R11 Analyst: how commercial eye-contact correction works (public sources only)

Date: 19 Dec 2026. Sources: vendor docs, public source code (Locked Gaze is open source on GitHub), patents, papers, press.
No binaries or weights were downloaded or inspected. Each claim is tagged:
**[FACT]** stated in a cited public source. **[INFER]** my reasoning from public facts. **[SPEC]** speculation.

---

## 0. One-line summary

Every shipping product except Apple's uses the same recipe. Detect the face, fit landmarks, then
**normalize a small eye patch** (about 256x64 for both eyes). A small network either **warps** the
patch with a flow field or **re-renders it** with an encoder-decoder. The result is blended back
**only inside an eyelid mask**. A **smooth gating curve** turns the effect off for big head or gaze
angles, blinks and low-confidence frames. Quality comes from the gating, smoothing and blending,
not from a bigger model.

---

## 1. Locked Gaze (macOS, free on Mac App Store, open-source app code)

- **Source:** https://github.com/albond/locked-gaze. AGPL-3.0 since 1.3; MIT up to 1.2.0. Repo created 20 Sep 2026; last push 17 Dec 2026. Weights are **not** in the repo. [FACT]
- **Model interface:** from `Models/README.md`, which is the public spec. [FACT]
  - **Face detector:** input `[1,3,208,368]` BGR, frame letterboxed to 368x208. It outputs a 13x23 grid of bbox distances (stride 16, scale 35) plus coverage, and coverage below 0.1 is ignored.
  - **Landmarks:** a 160x160 grayscale face crop goes in; 68 points plus per-point confidence come out. If mean confidence is at or below 0.15, correction is **bypassed**.
  - **Encoder:** input is a `[1,3,64,256]` **perspective-normalized patch of both eyes**. Head pose comes from landmarks, with virtual focal 1300 and normalization distance 600. Outputs: a 1344-dimensional embedding plus 12 "pseudo labels" (indices 10 and 11 are gaze pitch and yaw in radians).
  - **Decoder:** inputs are the embedding, the labels and the target `gaze_por` (pitch, yaw), where a target of [0,0] means "look at the camera". Outputs are the redirected 64x256 RGB patch **and 12 eyelid landmarks**.
- **Approach: generative (encoder-decoder re-render), with the result applied as a masked residual.** [FACT, from `Native/LGFramePipeline.mm`]
  The mask is the union of the original and redirected eyelid polygons, feathered with a 16-pixel border. The residual (decoded minus original), multiplied by mask and strength, is then warped back into the frame through the inverse homography.
- **Stability.** [FACT, same file]
  - Landmarks pass through a **One-Euro filter** (min cutoff 5, adaptive by speed, at 30 fps).
  - The face box passes through an 8-state **Kalman-style filter**. The filter resets when the face jumps outside the last box or its size changes by 20% or more.
  - Gaze gating uses a **quintic smoothstep**. Correction fades out as observed **eye gaze goes from 20 to 30 degrees** (yaw and pitch), as **head yaw goes from 25 to 30 degrees** and as **head pitch goes from 15 to 25 degrees**. The fade weight changes by at most 0.1 per frame, which is a rate limit with no pop.
  - A separate head-strength envelope fades from full to zero over 21 to 26 degrees up or down and 27 to 31 degrees sideways. Pitch and yaw are combined with an L4 norm, so the diagonal corners are cut.
  - **Blink:** eye aspect ratio below 0.65 times its running mean (or below 0.15) counts as a blink. During a blink the target becomes the observed gaze, so the real blink passes through.
- **"Natural Eye Movements" (v1.3.0):** small, deliberate offsets of a few degrees at most. The gaze sometimes drops just below the camera or moves along an imaginary text line. [FACT, CHANGELOG]
- **Hardware:** macOS 14+, Apple M2 or newer. Ships as a virtual camera, with a browser mode for managed Macs. [FACT]
- **[INFER] The model interface looks like NVIDIA's Maxine design.** The 256x64 two-eye patch, the encoder-decoder that also estimates gaze, the DetectNet-style face grid (stride 16, scale 35) and 68 landmarks with confidence all match NVIDIA's published Maxine design (section 2). That points to the same family of architecture. I have **not** verified where the weights came from and make no claim about it.

## 2. NVIDIA Broadcast / Maxine Eye Contact (NIM, AR SDK)

- **Docs:** https://docs.nvidia.com/nim/maxine/eye-contact/latest/overview.html
- **Blog:** https://developer.nvidia.com/blog/improve-human-connection-in-video-conferences-with-nvidia-maxine-eye-contact
- **Model card:** https://build.nvidia.com/nvidia/eyecontact/modelcard
- **Approach: generative.** [FACT]
  - The model card calls it a GAN.
  - It is a "disentangled encoder-decoder". The encoder estimates the gaze angle plus embeddings that separate lighting, white balance and blur from skin, eye shape, **eyeglasses**, gaze and head pose. The decoder re-renders the eyes at the target angle.
  - Losses: L1 reconstruction, an L2 functional (feature) loss to keep the iris position, and a disentanglement loss.
- **Input:** face tracker gives 2D landmarks and 6DOF head pose; the face is normalized; a **256x64 eye patch** is cropped; the result is blended back with the inverse transform. [FACT]
- **Training data:** about 4 million images, about 25% synthetic, added to widen the range of eye colour and shape. [FACT]
- **Latency:** under 5 ms per frame on NVIDIA GPUs with TensorRT. [FACT]
- **Head motion and limits:** [FACT]
  - The recommended working cone is about **20 degrees** of pitch and yaw. Redirection weakens away from centre.
  - The effect is disabled beyond a head-rotation threshold (value not published).
  - It **fades gradually**, at a speed tuned to look like natural eye motion, instead of switching off abruptly. It is fully off once the redirect angle is close to the real gaze.
  - Blinks are detected and preserved. Low landmark confidence (an occlusion) disables the effect.
  - The SDK exposes temporal-filter and eye-size sensitivity knobs.
- **Broadcast app history:** beta in 1.4 (Jan 2023). Release notes since then mention "more stable eye colour" and "gaze stability and subtle random eye movements for a more natural look". [FACT] Release notes: https://www.nvidia.com/en-gb/geforce/broadcasting/broadcast-app/release-notes/
- **Known complaints:** early reviews called it "terrifying and hilarious" because of unnatural fixed stares and the uncanny look on large angles (https://www.tomshardware.com/news/testing-nvidia-broadcast-eye-contact). [FACT: headline only; the article body was paywalled or truncated]
- **Requirements:** both eyes must be visible and within feasible limits. [FACT: model card]

## 3. Apple FaceTime "Eye Contact" (was "Attention Correction")

- **Timeline:** shipped in iOS 13 betas in 2019, then as "Eye Contact" in iOS 14 settings. [FACT] Requires a TrueDepth camera and ARKit 3; launch devices were iPhone XS and XR, not iPhone X.
- **Approach: 3D-guided geometric warp, not generative.** [FACT, from developer demos]
  - ARKit's depth and face mesh locate the eyes, and the eye region is warped.
  - The proof: a glasses arm passed in front of the eyes visibly **bends**, so neighbouring pixels are displaced and not re-synthesized.
  - Sources: https://9to5mac.com/2019/07/03/facetime-eye-contact-correction-in-ios-13-uses-arkit/ and https://appleinsider.com/articles/19/07/03/hands-on-with-apples-facetime-attention-correction-feature-in-ios-13
- **Resolution and latency:** not published. [SPEC] It runs on the ANE or GPU at video-call frame rate, using the 3D mesh to define warp vectors.
- **Limitations:** warp artifacts on straight lines (glasses frames) and on the nose bridge. [FACT] [SPEC] Large angles are presumably gated off, as everywhere else.
- **Patent and litigation (2025–2026):**
  - EyesMatch sued Apple at the Unified Patent Court on 5 Dec 2025 over **EP2936439**, "Devices, Systems and Methods of Capturing and Displaying Appearances". It reportedly asserts the "eye adjustment" claims. Microsoft and Samsung earlier settled or licensed the same patent. [FACT]
  - Sources: https://appleinsider.com/articles/26/01/20/apple-facetime-eye-contact-feature-hit-by-patent-troll-in-eu-court , https://ipverse.greyb.com/patents/EP2936439 , https://www.juve-patent.com/cases/microsoft-and-eyesmatch-agree-on-licence-for-gaze-correction-patents/
  - I could not read the claim text, so the claim scope is unknown.
- **Related Apple patents:** US 12,487,667 "Corrected gaze direction and origin" (Dec 2025) and US 12,444,237 "Synthetic gaze enrollment" (Oct 2025). Both concern gaze *tracking* for headsets, **not** video-call correction. [FACT, title and assignee level only]

## 4. Microsoft: Surface Eye Contact (2020) and Windows Studio Effects (Copilot+)

- **History:**
  - Surface Pro X, 2020: ran on the SQ1 NPU and applied system-wide to calls and recordings. https://techcommunity.microsoft.com/blog/surfaceitpro/new-ai-driven-eye-contact-feature-for-surface-pro-x/1602451 [FACT]
  - Windows Studio Effects now has two modes. **Standard** is a "subtle correction". **Teleprompter** is "advanced AI, more natural", Snapdragon Copilot+ only, and needs an NPU of more than 40 TOPS. It runs as a camera driver-level effect, so it works in every app, and Microsoft warns of a battery cost. https://support.microsoft.com/en-us/windows/ai/ai-features/windows-studio-effects [FACT]
- **Approach:** not published. [SPEC]
  - Standard is probably a small warp or flow model in the Intel/Kononenko style, which is cheap enough for low-TOPS NPUs.
  - Teleprompter is probably a heavier generative re-render that tolerates larger offsets, such as reading text below the camera. That would explain why it needs 40+ TOPS.
- **Microsoft patents (older but foundational):** [FACT]
  - **US6771303** (Yang and Zhang): stereo two-camera view synthesis. https://patents.google.com/patent/US6771303
  - **US6806898** (Toyama and Gemmell): track the head and eyes, then graphically manipulate gaze and head orientation. https://patents.google.com/patent/US6806898
- **Licensing:** Microsoft licensed the EyesMatch gaze-correction patents (JUVE link above). [FACT]

## 5. Intel: patents and paper (a likely blueprint for NPU and ISP-class products)

- **Paper:** Isikdogan, Gerasimow and Michael, "Eye Contact Correction using Deep Neural Networks" (WACV 2020), https://arxiv.org/abs/1906.05378 [FACT]
  - A CNN outputs a **vector field plus a brightness map**, not pixels. It redirects to centre with no geometry input and implicitly predicts the input gaze.
  - It is trained **bidirectionally** on **synthetic photoreal** eyes and runs in real time on a commodity CPU.
  - It uses "control mechanisms" to avoid creepy results.
- **US11024002B2 / US11699217** "Generating gaze corrected images using bidirectionally trained network" (Intel; priority March 2019). https://patents.google.com/patent/US11024002B2/en [FACT]
  - Key elements: a CNN produces a **vector field and a brightness map**. Training uses shared weights: forward is input to centre, and backward is corrected image to original angle, with a reconstruction loss for reversibility.
  - It explicitly avoids GAN pixel generation so that no lashes are hallucinated.
  - A **control block scales the correction strength** by the product of 0-to-1 factors: face size, distance from centre, head pose, eye opening and motion magnitude.
  - An **alpha-beta filter** on the motion vectors gives temporal stability.
- **US10664949B2** "Eye contact correction in real time using machine learning" (Intel; priority April 2016). https://patents.google.com/patent/US10664949B2/en [FACT]
  - It computes HOG on the eye region, reduces it with PCA, and runs a random forest whose leaves are **motion vector fields**. The eye is warped by that field.
  - It is trained on pairs about 10 degrees apart.
- **US10423830** "...neural network based machine learning" (Intel). https://patents.google.com/patent/US10423830 [FACT, title and abstract level]

## 6. Skolkovo / Kononenko & Lempitsky (warp-field origin, licensed into products) [FACT]

- **US10891478B2** and continuation **US11908241**, "Method for correction of the eyes image using machine learning" (priority March 2015). https://patents.google.com/patent/US10891478B2/en
- **Key claim:** output pixel `O(x,y) = I(x+u(x,y), y+v(x,y))`. The displacement (u,v) is predicted per pixel by an ML predictor (decision forest or neural net) using appearance and position tests relative to eye landmarks.
- **Training:** pairs of the same person and head pose with a fixed 5 to 20 degree gaze difference. Left eyes are mirrored to share one model.
- **Lineage:** [SPEC] This is the "DeepWarp"-family idea, and it is the conceptual parent of the warp-based products.

## 7. Dell patent (eye replacement): US9538130B1, "Dynamic gaze correction for video conferencing" [FACT]

- https://patents.google.com/patent/US9538130B1/en
- It detects the face and eye region. If the eyes are not forward, it **substitutes a stored forward-looking eye image** of the same person and sends the result.
- [INFER] This is the "template / enrolled eyes" approach. It is cheap but brittle under lighting and pose changes.

## 8. Descript Eye Contact (offline, cloud, video editor)

- **Docs:** https://help.descript.com/effects-animations-transitions/eye-contact , https://www.descript.com/eye-contact [FACT]
  - It is a cloud-processed AI effect that needs to be online and uses credits.
  - It needs **one clear face**, a large and well-lit face, and correct orientation. Variable-frame-rate video can break it.
  - It **skips sections** when the subject looks far away, turns the head or leaves the frame.
  - **Large offsets** (script far from the lens) are not corrected. **Glasses glare** makes results unnatural.
- **Third-party reviews:** convincing only for "a few degrees"; large shifts look fixed or uncanny. https://filmora.wondershare.com/video-editor-review/descript-eye-contact-review.html [FACT: secondary source]
- **Approach:** not disclosed. [SPEC] Because it runs offline, it can use bidirectional temporal smoothing (it sees future frames) and heavier generative models. Its behaviour (skip-on-large-angle) is the same gating pattern as Maxine's.

## 9. Captions (Mirage) Eye Contact (offline, mobile and web)

- **Docs:** https://captions.ai/help/docs/visual/eye-contact.md , https://captions.ai/eye-contact [FACT]
  - A one-toggle effect on uploaded or recorded video.
  - Vendor claims: it detects "looking at a script, glancing off to the side, and **nervous blinks**", and it "preserves your expressions".
  - Their advice: put the script **slightly above or beside** the camera, not below it, and keep the face close enough that "the whites of the eyes are fully visible".
- **Approach:** not disclosed. [SPEC] Mirage is a generative-video company, so it is probably a generative eye or face re-render. Their own advice (keep the offset small, keep the eyes large) implies the same angle limits as everyone else.

## 10. Sieve Eye Contact API (offline, $0.10/min, launched Oct 2024)

- **Sources:** https://the-decoder.com/ai-software-fixes-eye-contact-in-videos-for-10-cents-a-minute/ and search summaries of Sieve's blog. The original blog URL now returns 404 after the domain move to sieve.ai. [FACT]
  - Pipeline: the eye patch is normalized using 2D landmarks and 3D head pose, then goes through a gaze redirection network and is blended back with the inverse transform.
  - Correction **strength varies with head pose** (an "accommodate" style option).
  - Redirection **pauses when tracking confidence is low** (blinks, occlusion).
  - An optional **look-away** setting lets the eyes drift away from the camera at times.
  - Extreme poses and low resolution degrade results.
- [INFER] The description reads almost word for word like NVIDIA Maxine's docs. It is likely built on Maxine Eye Contact or an equivalent.

## 11. Camo (Reincubate)

- No AI gaze correction found. Camo's eye-contact guidance is a hardware and UX workaround: a **transparent, always-on-top preview window** placed over the notes near the lens. https://reincubate.com/support/how-to/make-eye-contact-on-video [FACT]
- Similar products take the same route, such as CueNotch (a teleprompter in the MacBook notch). This is the "reduce the angle instead of correcting it" strategy.

---

## Comparison table

| Product | Approach | Input / patch | Latency | Head-motion handling | Known limits |
|---|---|---|---|---|---|
| Locked Gaze | Generative encoder-decoder, masked residual blend | 368x208 detect, 160 landmarks, 256x64 two-eye patch | not published (M2+) | One-Euro on landmarks, Kalman box, smoothstep fade (gaze 20–30°, head yaw 25–30°, pitch 15–25°), 0.1/frame rate limit | Hands back to real eyes at large angles; blink pass-through |
| NVIDIA Maxine/Broadcast | Generative (GAN, disentangled enc-dec) | 256x64 eye patch | under 5 ms on RTX | Gradual fade outside about 20° cone; off past head threshold; temporal filter | Both eyes visible; uncanny on big angles; early eye-colour flicker (fixed in 2.0.1) |
| Apple FaceTime | 3D-guided warp (ARKit depth + mesh) | TrueDepth | real time | Face mesh tracking | Straight lines bend (glasses); TrueDepth devices only |
| Windows Studio Effects | Not published; Standard = subtle, Teleprompter = "advanced" | camera driver-level | NPU real time | n/a | Teleprompter only on Snapdragon with >40 TOPS; battery cost |
| Intel (paper, patents) | Warp vector field + brightness map | eye crops | real time on CPU | Control block multiplies 0–1 factors; alpha-beta filter | No hallucinated detail; limited range |
| Descript | Not published, offline cloud | full video | offline | Skips sections with big angle or head turn | One face; glasses glare; small offsets only |
| Captions | Not published (likely generative) | full video | offline | n/a | Needs eyes large; script above or beside the lens |
| Sieve | Maxine-like patch pipeline | full video | offline | Strength by head pose; pause on low confidence; look-away | Extreme poses; low resolution |
| Camo | No correction (UX workaround) | — | — | — | — |

---

## What these products have in common that a hobby project can replicate

1. **Normalize first, then correct a small canonical eye patch.**
   Use landmarks and solvePnP to get head pose. Build a perspective "virtual camera" homography (Locked Gaze: focal 1300, distance 600) and sample one fixed **256x64 two-eye patch**. The model only ever sees the same pose, scale and resolution, which is why small models work. Map the result back with the **inverse** homography.

2. **Paste back only a residual, only inside the eyelids, with a feathered mask.**
   Compute `delta = corrected - original_patch`. Multiply it by `feather(mask_original ∪ mask_redirected) * strength` and add it to the frame. Never paste the whole patch, so skin, brows and glasses frames stay real pixels. A warp variant (Intel, Apple, Kononenko) moves existing pixels with a flow field plus a brightness map, so nothing is hallucinated. That is the safest choice when the model is weak.

3. **Gate everything with smooth curves and a rate limit, never hard thresholds.**
   Strength is the product of 0-to-1 factors: gaze angle (full below about 20°, zero at about 30°), head yaw and pitch (pitch is less tolerant, at about 15–25°), landmark confidence, face size and eye openness. Pass each factor through a smoothstep, combine pitch and yaw with an L4 norm, and clamp the change to at most 0.1 per frame. Beyond range, **hand back the real eyes gradually**: redirect toward the person's own gaze so that no second iris appears.

4. **Stabilize the inputs, not just the output.**
   Put a One-Euro filter on the landmarks (fast motion gets less lag, stillness gets less jitter) and a Kalman or alpha-beta filter on the face box and motion vectors. **Reset the filters on jumps** (box centre outside the last box, or a size change of 20% or more). Most "shimmer" in hobby builds comes from unstable crops, not from the model.

5. **Treat blinks and "naturalness" as features.**
   Detect blinks with an EAR (eye aspect ratio) below 0.65 times its running mean, and during a blink set the target to the observed gaze so the real blink shows. Add a small **micro-motion** to the target, a few degrees at most: sometimes just below the lens, sometimes a drift along a reading line (Locked Gaze 1.3, NVIDIA Broadcast "subtle random eye movements", Sieve "look-away"). A frozen 100% stare is what reviewers call creepy. Also shrink the problem at its source: put notes right under or beside the lens (Camo, Captions advice), because every product fails above about 20–30°.

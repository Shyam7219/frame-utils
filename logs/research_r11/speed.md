# speed: EyeLock-Ours latency on Apple silicon (INTERIM, measured under heavy load)

Status: **PAUSED on the coordinator's order** (Mac overloaded: load average 20–44, RAM full). Every timing below was **measured under heavy load**. Treat the numbers as upper bounds and as rough ratios between options, not final figures. The per-stage breakdown on recorded video has NOT been measured yet (that run was stopped). I will re-run everything once the machine is quiet.

Machine: Apple M1, 8 GB, macOS 14.8.1. Software: onnxruntime 1.32.0, coremltools 9.0, torch 2.15, mediapipe 0.10.21. No camera was used, and no shipped file was changed. New code is in `proto/speed/`.

## 1. What the live app actually uses
- **Our pipeline is `eyelock_ours.py`.** The same file is copied to `windows_ours/` with `windows_ours/models/twoeye.onnx`.
  - Landmarks: MediaPipe FaceLandmarker in VIDEO mode, full 1280×720 frame.
  - Pose: SQPnP.
  - Normalisation: `warpPerspective` to a 256×64 two-eye patch.
  - Model: **ONNX Runtime on CPU**. CoreML EP is explicitly excluded in code ("flaky on macOS 14").
  - Post-processing: colour match, sharpen and EMA in float32, then **two full-frame 1280×720 `warpPerspective` calls** (eye image and alpha), a full-frame float blend, and pyvirtualcam.
  - Everything runs in one thread: `cap.read()` → `process` → `send`. There is no pipelining.
- **Shipped model:** `models_ours/twoeye.onnx` is md5-identical to `mf5_acc1.onnx`, so the checkpoint is `models_ours/mf5_acc1.pt`.
  - It is an ST-ED DenseNet encoder/decoder with InstanceNorm and ConvTranspose, plus a WarpHead with grid_sample.
  - Size: 38.5 M params, 147 MB fp32.
- **`live/eyelock.py` is the Locked Gaze variant.** It uses LG's Core ML `.mlmodelc`, not our model.

## 2. Model cost (hook count, exact)
**6.20 GMAC per frame (about 12.4 GFLOP):**
- decoder 4.84
- WarpHead 0.80
- encoder 0.55
- fc 0.01

The decoder's four 3×3 "trans" convolutions (464–848 channels) carry most of the compute. The fc layers carry most of the *weights* (a 3072×3072 layer alone is 9.4 M params) but almost no compute.

## 3. Model-only latency, measured under heavy load (ms per frame, batch 1)
| Backend | min | median | Output vs ORT fp32 |
|---|---|---|---|
| ORT CPU, default threads (finish_B, quieter machine) | ~63 | – | ref |
| ORT CPU, default threads (now) | 89.8 | 105.6 | ref |
| ORT CPU, 2 / 4 threads | 113.8 / 102.9 | 119.7 / 165.4 | ref |
| ORT CoreML EP, MLProgram, GPU (first run, quieter) | 72.8 | 76.5 | identical |
| ORT CoreML EP, MLProgram, ANE (first run) | 85.1 | 91.4 | identical (the ANE is not really used) |
| ORT CoreML EP, NeuralNetwork, ANE / GPU / ALL (loaded) | 137 / 1975 / 618 | 168 / 3435 / 1144 | max 0.09 |
| **coremltools ML Program fp16, CPU_AND_NE (ANE)** | **11.4** | **14.1–15.5** | **WRONG: max 207, mean 24 grey** (random input) |
| coremltools fp16, ALL | 16.1 | 26–29 | wrong, same as ANE |
| coremltools fp16, CPU_AND_GPU | 59.1 | 94–131 (the GPU is shared with other jobs) | OK: max 13.9, mean 0.8 grey |
| coremltools fp16, CPU_ONLY | 104.6 | 316–339 | OK: max 22.6, mean 1.3 grey |

**Readings:**
- **ORT CoreML EP gives no real gain.** It splits the graph into 8 partitions (288 of 298 nodes run in CoreML), and each partition boundary copies data back to the CPU. The NeuralNetwork format is very slow on the GPU. This supports the shipped decision to stay off the EP.
- **Direct coremltools conversion on the ANE is about 5–7× faster than ORT CPU**, even with the machine loaded: 11–15 ms against 90–105 ms. On an idle machine it should be lower still.
- **But the ANE output is numerically broken.** The encoder's gaze output is fine (0.0004 rad), but the image is wrong. My suspicion is fp16 overflow inside InstanceNorm (x² goes above the fp16 range) on the ANE.
- **The GPU fp16 path gives correct output.** A small 0.8 grey mean difference comes from fp16.

## 4. Planned next steps (not yet run)
1. **Fix the ANE image error.** `proto/speed/convert_variants.py` is written and not yet run. It tries:
   - `safein`: rewrite InstanceNorm with a 1/S pre-scale. This is mathematically identical because IN is scale-invariant.
   - `nowarp`: drop the WarpHead, to isolate grid_sample.
   - It checks the ANE output against torch fp32 on a real patch.
2. **Per-stage breakdown on `logs/reading_dots/raw.mp4`.** `proto/speed/bench_stages.py` is written: a timed copy of the shipped `_process`, with a pixel check against the real Pipeline. It times these stages:
   - decode, rgb, landmarks, pose, norm-warp, model, patch post, back-warp, composite.
   - It also compares variants: `ship`, `roi` (back-warp and blend only inside the eye ROI, uint8) and `roi_lm2` (MediaPipe at half resolution).
3. **Threading:** run capture, MediaPipe and the model as a 2–3 stage pipeline.

## Files
- `proto/speed/bench_model_ort.py`: ORT CPU vs CoreML EP.
- `proto/speed/convert_coreml.py`: mf5_acc1.pt → `proto/speed/models/redirector_{fp16,fp32}.mlpackage`, plus the MAC count.
- `proto/speed/bench_model_cml.py`: Core ML latency per compute unit, plus the difference against ORT.
- `proto/speed/convert_variants.py`: ANE accuracy fixes (pending).
- `proto/speed/bench_stages.py`: per-stage timing on recorded video (pending).

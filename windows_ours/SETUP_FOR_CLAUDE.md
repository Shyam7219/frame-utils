# EyeLock-Ours: Windows setup (instructions for Claude Code)

EyeLock-Ours runs eye-contact correction **entirely on this Windows PC**, using our own trained model.
It reads this PC's webcam and outputs the corrected video as **OBS Virtual Camera**. No Mac is needed.

How it works:
1. MediaPipe Face Landmarker finds the face, eyelids and head pose.
2. `models/twoeye.onnx` (our model) redraws both eyes looking at the camera.
3. The program matches the colour and sharpness of the redrawn eyes to the camera and blends them inside the eyelids.

**Personal use only.** The model was fine-tuned from ST-ED (NVIDIA, non-commercial) on MPIIFaceGaze
(non-commercial). Do not publish or redistribute `models/twoeye.onnx`.

## Steps

1. **Install Python 3.12 and the packages.** Run from this folder:
   ```powershell
   winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
   # open a NEW PowerShell window, then:
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install "mediapipe==0.10.21" "protobuf<5" onnxruntime-directml opencv-python numpy pyvirtualcam
   ```
   If `onnxruntime-directml` fails to install, use `onnxruntime` instead (CPU only, about 8 fps slower).

2. **Install OBS Studio.** It provides the "OBS Virtual Camera" driver; OBS does not need to be open.
   ```powershell
   winget install --id OBSProject.OBSStudio -e --accept-source-agreements --accept-package-agreements
   ```
   If pyvirtualcam later says the virtual camera is missing, open OBS once, click **Start Virtual
   Camera**, then **Stop**, and close OBS.

3. **First run.** Ask the user to close any app that is using the webcam (Meet, Zoom, Teams, the
   Camera app). Then run:
   ```powershell
   $env:EYELOCK_OURS_MODEL = "$PWD\models\twoeye.onnx"; $env:EYELOCK_LANDMARKER = "$PWD\models\face_landmarker.task"
   .\.venv\Scripts\python.exe .\eyelock_ours.py --camera 0
   ```
   - The program prints a line like `fps 20.0 corrected` every 5 seconds.
   - If no picture comes through, try `--camera 1`.
   - If the correction looks too weak, add `--strength 1.2`.

4. **Desktop shortcut.** Create a shortcut that runs the following:
   `powershell -WindowStyle Minimized -Command "cd '<this folder>'; $env:EYELOCK_OURS_MODEL='<this folder>\models\twoeye.onnx'; $env:EYELOCK_LANDMARKER='<this folder>\models\face_landmarker.task'; .\.venv\Scripts\python.exe .\eyelock_ours.py --camera 0"`.
   Name it **EyeLock Ours**.

5. **Verify.** **Wait for the user to say "ready"** before testing. Then, in https://meet.google.com,
   go to **Settings → Video → Camera → OBS Virtual Camera**. Ask the user to look down and to the
   sides; the eyes should move back towards the camera.

Daily use: double-click **EyeLock Ours**, then choose **OBS Virtual Camera** in the meeting app.
Keep the PowerShell window minimised during screen sharing.

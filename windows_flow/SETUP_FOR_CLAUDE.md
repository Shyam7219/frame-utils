# EyeLock-Flow: Windows setup (instructions for Claude Code)

EyeLock-Flow corrects eye contact **entirely on this Windows PC**. No Mac is needed.
It uses this PC's webcam and outputs the corrected video as **OBS Virtual Camera**.

How it works:
1. MediaPipe Face Landmarker (Apache-2.0) finds the face and iris points.
2. `warp.onnx` (icontact, MIT/Apache-2.0) predicts a flow field and a brightness map per eye.
3. The program moves the user's **real** eye pixels along that flow, so the eyes stay sharp and keep
   their true colour.

All model files are in `models/` and are licensed for redistribution. See
`models/icontact/LICENSE.txt` and the MediaPipe Apache-2.0 licence.

## Steps

1. **Install Python 3.12 and the packages.** Run from this folder:
   ```powershell
   winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
   # open a NEW PowerShell window, then:
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install "mediapipe==0.10.21" onnxruntime-directml opencv-python numpy pyvirtualcam
   ```
   If `onnxruntime-directml` fails to install, use `onnxruntime` instead (CPU only).

2. **Install OBS Studio.** It provides the "OBS Virtual Camera" driver; OBS does not need to be open.
   ```powershell
   winget install --id OBSProject.OBSStudio -e --accept-source-agreements --accept-package-agreements
   ```
   If pyvirtualcam later says the virtual camera is missing, open OBS once, click
   **Start Virtual Camera**, then **Stop**, and close OBS.

3. **First run.** Ask the user to close any app that is using the webcam (Meet, Zoom, Teams, the
   Camera app). Then run:
   ```powershell
   $env:EYELOCK_FLOW_MODELS = "$PWD\models"
   .\.venv\Scripts\python.exe .\eyelock_flow.py --camera 0
   ```
   - The program prints a line like `fps 25.0 corrected` every 5 seconds.
   - If no picture comes through, try `--camera 1`.
   - If the correction looks too weak, add `--strength 1.4`.
   - For an external webcam mounted on top of the monitor, add `--camera-above 8`. That value is in
     degrees: how far above the centre of the screen the camera sits.

4. **Desktop shortcut.** Create a shortcut that runs the following:
   `powershell -WindowStyle Minimized -Command "cd '<this folder>'; $env:EYELOCK_FLOW_MODELS='<this folder>\models'; .\.venv\Scripts\python.exe .\eyelock_flow.py --camera 0"`.
   Name it **EyeLock Camera**.

5. **Verify.** In https://meet.google.com, go to **Settings → Video → Camera → OBS Virtual
   Camera**. Ask the user to look down and to the sides; the eyes should move back towards the
   camera.

Daily use: double-click **EyeLock Camera**, then choose **OBS Virtual Camera** in the meeting app.
Keep the PowerShell window minimised during screen sharing.

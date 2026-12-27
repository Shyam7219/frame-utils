# EyeLock: Windows setup (instructions for Claude Code)

Read all of this before you run anything.

## What this kit does

EyeLock corrects eye contact in video calls: the user's eyes appear to look at the camera.

- **This Windows PC's own webcam** films the user.
- The **correction engine runs on the user's Mac**. It needs Apple's Core ML and model files
  licensed only for that Mac, and neither can be installed on Windows.
- `eyelock_client.py` (this folder) captures the Windows webcam, sends each frame to the Mac
  engine (TCP port **8766**), receives the corrected frame, and publishes it as
  **OBS Virtual Camera**. Meet, Zoom and Teams on Windows then select that camera.
- If the Mac is unreachable, the client passes the plain webcam through, so the call never
  freezes.

Do not try to install Core ML, Locked Gaze, or any gaze model on Windows. Nothing here needs them.

## Files

| File | Purpose |
|---|---|
| `eyelock_client.py` | Webcam → Mac engine → OBS Virtual Camera (Python) |
| `start-eyelock-camera.ps1` | Launches the client using the saved Mac IP |
| `SETUP_FOR_CLAUDE.md` | This file |

## Steps

### 0. Mac IP
`mac-ip.txt` already contains the Mac's address from packaging time, currently `10.169.88.237`.
Ask the user to confirm it. On the Mac, `eyes-on-windows` prints the current IP; if it differs,
write the new IP into `mac-ip.txt`. Both computers must be on the **same Wi-Fi**.
The engine on the Mac must be running (`eyes-on-windows`). Claude on the Mac starts it when the
user asks, and can see on its side when this PC connects.

### 1. Check that the Mac engine is reachable
```powershell
Test-NetConnection -ComputerName <MAC_IP> -Port 8766 | Select-Object TcpTestSucceeded
```
Expected: `True`. If it is `False`:
- Confirm `eyes-on-windows` is running on the Mac. If macOS showed "Allow incoming
  connections" for Python, the user must click **Allow**.
- Confirm both machines are on the same network. Guest or office Wi-Fi often blocks
  device-to-device traffic; a phone hotspot or an Ethernet cable works around that.
- Do not change Windows Firewall rules. This PC only makes outgoing connections.

### 2. Install Python 3.12 and the packages
```powershell
winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements
# open a NEW PowerShell window, then from this folder:
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install opencv-python numpy pyvirtualcam
```

### 3. Install OBS Studio (it provides the "OBS Virtual Camera" driver)
```powershell
winget install --id OBSProject.OBSStudio -e --accept-source-agreements --accept-package-agreements
```
OBS does not need to be open during calls. Installing it registers the virtual camera.
If `pyvirtualcam` later reports that the OBS virtual camera is not installed, ask the user to
open OBS once, click **Start Virtual Camera**, click **Stop Virtual Camera**, and close OBS.

### 4. First run (connection test)
Ask the user to **close Meet, Zoom, Teams and any app using the webcam** first. A Windows webcam
can be used by only one app at a time.
```powershell
.\.venv\Scripts\python.exe .\eyelock_client.py --mac <MAC_IP> --seconds 20
```
Expected output:
- `camera: using index N`
- `virtual camera: OBS Virtual Camera ...`
- `connected to EyeLock engine at <MAC_IP>:8766`
- Lines like `fps 25.0   delay 120 ms` every 5 seconds.

Fixes:
- "No live webcam found": add `--camera 0`, then `--camera 1`, and so on.
- `fps` below 15 or `delay` above 300 ms: suggest 5 GHz Wi-Fi or Ethernet, or add
  `--quality 75`.

### 5. Save the IP and create the desktop shortcut
```powershell
powershell -ExecutionPolicy Bypass -File .\start-eyelock-camera.ps1 -MacIp <MAC_IP>
# stop it with Ctrl+C after it connects, then:
$kit = (Get-Location).Path
$s = (New-Object -ComObject WScript.Shell).CreateShortcut("$env:USERPROFILE\Desktop\EyeLock Camera.lnk")
$s.TargetPath = "powershell.exe"
$s.Arguments  = "-ExecutionPolicy Bypass -WindowStyle Minimized -File `"$kit\start-eyelock-camera.ps1`""
$s.WorkingDirectory = $kit
$s.Save()
```

### 6. Verify in a call
With the client running, ask the user to open https://meet.google.com and go to
**Settings → Video → Camera → OBS Virtual Camera**. They should see their corrected video.
Ask them to look down and to the sides; the eyes should stay on the camera.

## Daily use (tell the user this)

1. On the Mac, run `eyes-on-windows`.
2. On Windows, double-click **EyeLock Camera**. A minimised PowerShell window keeps it running.
3. In Meet, Zoom or Teams, choose **OBS Virtual Camera**. Keep the microphone as normal.
4. After the call, close the EyeLock window on Windows and run `eyes-off` on the Mac.

For screen sharing, the EyeLock window is minimised, so a full-screen share shows only the
taskbar button. Keep it minimised.
If the Mac's IP changes, run `start-eyelock-camera.ps1 -MacIp <new IP>` once.

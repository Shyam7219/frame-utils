# EyeLock camera for Windows: this PC's webcam -> Mac engine -> "OBS Virtual Camera".
# Usage (first time):  powershell -ExecutionPolicy Bypass -File start-eyelock-camera.ps1 -MacIp 192.168.1.20
#        (later runs reuse the saved IP; pass -Camera N to choose another webcam)

param([string]$MacIp = "", [int]$Camera = -1)

$ErrorActionPreference = "Stop"
$kit = Split-Path -Parent $MyInvocation.MyCommand.Path
$cfg = Join-Path $kit "mac-ip.txt"
if ($MacIp) { Set-Content -Path $cfg -Value $MacIp -Encoding ascii }
elseif (Test-Path $cfg) { $MacIp = (Get-Content $cfg -Raw).Trim() }
else { throw "First run needs -MacIp (shown by `eyes-on-windows` on the Mac)." }

$py = Join-Path $kit ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Python environment missing. Follow SETUP_FOR_CLAUDE.md step 2." }

# The webcam can only be used by one app: make sure Meet/Zoom are NOT using the real webcam.
Write-Host "Starting EyeLock: webcam -> Mac ($MacIp) -> OBS Virtual Camera. Close this window to stop." -ForegroundColor Green
& $py (Join-Path $kit "eyelock_client.py") --mac $MacIp --camera $Camera

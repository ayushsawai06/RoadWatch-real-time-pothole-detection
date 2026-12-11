# RoadWatch: real-time pothole detection

RoadWatch is a local-first road-surface monitoring system. It captures road imagery, runs a YOLO computer-vision model, and records detections and alerts for review. The browser camera and ESP32-CAM both send frames to the Python inference host; the ESP32-CAM is a capture device, not a YOLO inference processor.

## Workflow

```mermaid
flowchart TD
    BrowserCam["Browser webcam"] -->|"JPEG frames"| API["Flask API"]
    Media["Image or video upload"] -->|"image / sampled frames"| API
    ESP32["ESP32-CAM"] -->|"JPEG over local Wi-Fi"| API

    API --> Prep["Decode and validate frame"]
    Prep --> YOLO["YOLO / CNN inference"]
    YOLO --> Result["Boxes, classes, confidence, timing"]
    Result --> Store["SQLite telemetry"]
    Result --> Threshold{"Pothole count meets alert threshold?"}
    Threshold -->|"Yes"| Alert["Raise pothole alert"]
    Threshold -->|"No"| Dashboard["RoadWatch dashboard"]
    Alert --> Dashboard
    Store -->|"Recent event history"| Dashboard
```

Each processed frame is recorded in SQLite, including frames with no detections. Alerts are returned to the dashboard/API when a frame meets the configured threshold.

## What is included

- Python/Flask service for image uploads, sampled video analysis, browser webcam frames, and ESP32-CAM JPEG frames.
- YOLO inference with confidence scores and bounding boxes. Segmentation checkpoints are also accepted; their detection boxes are returned.
- SQLite telemetry for every processed frame, including frames with zero detections, and a configurable pothole alert threshold.
- Browser dashboard with live camera preview, inference overlays, media upload, alert state, and recent telemetry.
- ESP32-CAM (AI Thinker pinout) firmware that captures JPEG frames and posts them to the host over the local Wi-Fi network.
- Existing training dataset and model/checkpoint files are retained locally but excluded from Git because of their size and provenance.

## Hardware

### Inference host

- Windows, Linux, or macOS computer; a modern multi-core CPU is sufficient for basic CPU inference.
- Optional NVIDIA GPU with a compatible CUDA/PyTorch installation for higher throughput.
- A compatible YOLO checkpoint (`.pt`). The current application defaults to the existing `new.pt` in the project root.
- Internet access is not needed at runtime after dependencies and model weights are available.

### Camera node

- ESP32-CAM AI Thinker board with camera module.
- Stable 5 V power supply (typically 2 A recommended for ESP32-CAM operation).
- 2.4 GHz Wi-Fi network shared with the inference host.
- USB-to-serial programmer for flashing, if the ESP32-CAM board does not include USB.

The browser camera can be used without the ESP32 hardware. Browser camera access generally requires `localhost` or HTTPS.

## Software

- Python 3.10 or later and `pip`.
- Flask, NumPy, OpenCV, Ultralytics, and the compatible PyTorch build installed by the selected Ultralytics/PyTorch package set.
- Arduino IDE or Arduino CLI with the ESP32 board support package. Select the AI Thinker ESP32-CAM board and install the ESP32 camera libraries provided by that package.

For GPU inference, install the PyTorch build matching the host's CUDA driver before installing Ultralytics, following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Setup on Windows

Run these commands from the project directory in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PowerShell execution policy may prevent environment activation; in that case, invoke the virtual-environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The `.venv` directory is local and intentionally excluded from Git. If Python 3.14 or a specific accelerator is not supported by the available PyTorch wheel, install a supported Python version or follow PyTorch's platform-specific installation instructions.

## Configure and run

1. Make a compatible YOLO checkpoint available locally. By default, the service looks for `new.pt` at the project root. To use another checkpoint:

   ```powershell
   $env:POTHOLE_MODEL = "C:\path\to\your\best.pt"
   ```

2. Optional settings:

   ```powershell
   $env:POTHOLE_CONFIDENCE = "0.4"
   $env:POTHOLE_ALERT_THRESHOLD = "1"
   $env:POTHOLE_VIDEO_STRIDE = "5"
   $env:POTHOLE_MAX_VIDEO_FRAMES = "300"
   ```

3. Start the server:

   ```powershell
   python app.py
   ```

4. Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Use the dashboard to analyze images/videos or start a browser camera.

The service binds to localhost by default. To receive frames from an ESP32 on the LAN, bind to the host's LAN interface (for example `$env:POTHOLE_HOST = "0.0.0.0"`), allow the chosen port through the host firewall only on a trusted private network, and configure the ESP32 with the host's private IP. Do not expose this development server directly to the public internet.

## API

- `GET /health` — service and local checkpoint availability.
- `POST /api/detect` — multipart image field named `file`; returns detections, timing, frame dimensions, and alert state.
- `POST /api/edge/frame` — accepts either a multipart `file` or raw `image/jpeg` request body from a camera node.
- `POST /api/video` — multipart video field named `file`; samples frames according to `POTHOLE_VIDEO_STRIDE` and caps work at `POTHOLE_MAX_VIDEO_FRAMES`.
- `GET /api/telemetry` — latest 50 inference events, newest first.

Bounding boxes are `[x1, y1, x2, y2]` pixel coordinates in the original frame. An alert is raised when a frame contains at least `POTHOLE_ALERT_THRESHOLD` detections. Events are stored in `instance/telemetry.sqlite3` by default.

## ESP32-CAM setup

1. Open `arduino/webcam1/webcam1.ino` in Arduino IDE and select **AI Thinker ESP32-CAM**.
2. Copy `arduino/webcam1/secrets.example.h` to `arduino/webcam1/secrets.h`.
3. Set the private 2.4 GHz Wi-Fi SSID/password and the inference host's URL in `secrets.h`, for example `http://192.168.1.25:5000/api/edge/frame`. Never commit `secrets.h`.
4. Start the Python server with a LAN-reachable bind address, then flash and open the serial monitor at 115200 baud.
5. Confirm `GET /api/telemetry` contains events with source `esp32-camera`.

The firmware sends one JPEG frame roughly every two seconds over local HTTP. Use a trusted network; the development endpoint does not provide authentication or transport encryption.

## Dataset and training

The retained dataset contains 665 annotated images (465 train, 133 validation, 67 test) in YOLO format. The supplied `dataset/data.yaml` paths are relative to the dataset folder. The source dataset documentation attributes the export to Roboflow and lists CC BY 4.0; retain the dataset attribution and verify the terms for your intended use.

Training artifacts, videos, checkpoints, and dataset images are deliberately not committed. Keep the existing local assets or provide your own checkpoint through `POTHOLE_MODEL`. Model quality and real-time speed depend on the checkpoint, input resolution, and host hardware; benchmark on the target deployment device before relying on alerts operationally.

## Tests

Run the focused API and telemetry tests:

```powershell
python -m unittest discover -s tests -v
```

The automated tests use a deterministic fake YOLO model, so they validate request handling, response shape, alerts, and telemetry without downloading weights. For a real model smoke test, start the app with your checkpoint, post a road image to `/api/detect`, and inspect the response and telemetry. Physical ESP32 testing requires the hardware and configured local Wi-Fi.

## Security and privacy

- Credentials were found in legacy project files and have been removed from the cleaned source. Rotate the Wi-Fi and Firebase credentials that were previously embedded; do not reuse them.
- Do not commit `.env`, `arduino/webcam1/secrets.h`, API keys, or passwords.
- Uploaded media is processed in memory or a temporary file and video temporary files are removed after processing. Telemetry stores detection metadata, not frame images.
- Checkpoints are loaded with Ultralytics' restricted `weights_only` loader, and automatic runtime package installation is disabled. A checkpoint that requires unsafe or unsupported pickle globals is rejected rather than loaded unsafely.
- Camera frames are processed by this host; use only with appropriate permission and local privacy safeguards.

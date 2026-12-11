import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request


ROOT = Path(__file__).resolve().parent


class ModelUnavailable(RuntimeError):
    pass


def _decode_image(payload):
    import cv2
    import numpy as np

    return cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _scalar(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (list, tuple)):
        return value[0]
    return value


def _predict(model, frame, confidence):
    predictions = model.predict(source=frame, conf=confidence, verbose=False)
    detections = []
    for result in predictions:
        for box in result.boxes or []:
            class_id = int(_scalar(box.cls))
            names = model.names
            class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
            coordinates = box.xyxy[0].tolist()
            detections.append({
                "class": str(class_name),
                "confidence": round(float(_scalar(box.conf)), 4),
                "bbox": [round(float(value), 2) for value in coordinates],
            })
    return detections


def create_app(model=None, image_decoder=None, settings=None):
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_mapping(
        MODEL_PATH=os.environ.get("POTHOLE_MODEL", str(ROOT / "new.pt")),
        CONFIDENCE=float(os.environ.get("POTHOLE_CONFIDENCE", "0.4")),
        ALERT_THRESHOLD=int(os.environ.get("POTHOLE_ALERT_THRESHOLD", "1")),
        VIDEO_FRAME_STRIDE=int(os.environ.get("POTHOLE_VIDEO_STRIDE", "5")),
        MAX_VIDEO_FRAMES=int(os.environ.get("POTHOLE_MAX_VIDEO_FRAMES", "300")),
        DATABASE_PATH=os.environ.get(
            "POTHOLE_DATABASE", str(Path(app.instance_path) / "telemetry.sqlite3")
        ),
        MAX_CONTENT_LENGTH=200 * 1024 * 1024,
    )
    if settings:
        app.config.update(settings)
    if app.config["ALERT_THRESHOLD"] < 1:
        raise ValueError("ALERT_THRESHOLD must be at least 1")
    if app.config["VIDEO_FRAME_STRIDE"] < 1 or app.config["MAX_VIDEO_FRAMES"] < 1:
        raise ValueError("Video frame stride and frame limit must be at least 1")

    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    Path(app.config["DATABASE_PATH"]).parent.mkdir(parents=True, exist_ok=True)
    app.extensions["pothole_model"] = model
    decoder = image_decoder or _decode_image

    with closing(sqlite3.connect(app.config["DATABASE_PATH"])) as connection:
        with connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    detection_count INTEGER NOT NULL,
                    alert INTEGER NOT NULL,
                    detections_json TEXT NOT NULL
                )"""
            )

    def get_model():
        loaded_model = app.extensions["pothole_model"]
        if loaded_model is None:
            model_path = Path(app.config["MODEL_PATH"])
            if not model_path.is_file():
                raise ModelUnavailable(
                    "Model checkpoint not found. Set POTHOLE_MODEL to a YOLO .pt file."
                )
            os.environ["ULTRALYTICS_SAFE_LOAD"] = "true"
            os.environ["YOLO_AUTOINSTALL"] = "false"
            try:
                import torch
                from ultralytics import YOLO
            except ImportError as error:
                raise ModelUnavailable(
                    "Ultralytics is not installed. Install dependencies from requirements.txt."
                ) from error
            if not hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"):
                raise ModelUnavailable(
                    "This PyTorch version cannot safely load checkpoints. Upgrade PyTorch to 2.6 or later."
                )
            loaded_model = YOLO(str(model_path))
            app.extensions["pothole_model"] = loaded_model
        return loaded_model

    def save_telemetry(source, detections):
        recorded_at = _utc_now()
        alert = len(detections) >= app.config["ALERT_THRESHOLD"]
        with closing(sqlite3.connect(app.config["DATABASE_PATH"])) as connection:
            with connection:
                connection.execute(
                    """INSERT INTO telemetry
                       (recorded_at, source, detection_count, alert, detections_json)
                       VALUES (?, ?, ?, ?, ?)""",
                    (recorded_at, source, len(detections), int(alert), json.dumps(detections)),
                )
        return recorded_at, alert

    def process_frame(frame, source):
        started = time.perf_counter()
        detections = _predict(get_model(), frame, app.config["CONFIDENCE"])
        inference_ms = round((time.perf_counter() - started) * 1000, 2)
        recorded_at, alert = save_telemetry(source, detections)
        height, width = frame.shape[:2]
        return {
            "source": source,
            "timestamp": recorded_at,
            "frame_size": {"width": width, "height": height},
            "inference_ms": inference_ms,
            "detection_count": len(detections),
            "alert": alert,
            "detections": detections,
        }

    def decode_and_process(payload, source):
        if not payload:
            return jsonify({"error": "The uploaded image is empty."}), 400
        try:
            frame = decoder(payload)
        except ImportError:
            return jsonify({"error": "OpenCV and NumPy are required for image decoding."}), 503
        if frame is None:
            return jsonify({"error": "The uploaded file is not a readable image."}), 400
        try:
            return jsonify(process_frame(frame, source))
        except ModelUnavailable as error:
            return jsonify({"error": str(error)}), 503

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify({
            "status": "ok",
            "model_loaded": app.extensions["pothole_model"] is not None,
            "model_checkpoint_available": Path(app.config["MODEL_PATH"]).is_file(),
        })

    @app.post("/api/detect")
    def detect_image():
        uploaded = request.files.get("file")
        if uploaded is None:
            return jsonify({"error": "Send an image using the 'file' field."}), 400
        source = (
            "browser-camera"
            if request.form.get("source") == "browser-camera"
            else "image-upload"
        )
        return decode_and_process(uploaded.read(), source)

    @app.post("/api/edge/frame")
    def edge_frame():
        uploaded = request.files.get("file")
        payload = uploaded.read() if uploaded is not None else request.get_data()
        return decode_and_process(payload, "esp32-camera")

    @app.post("/api/video")
    def detect_video():
        uploaded = request.files.get("file")
        if uploaded is None:
            return jsonify({"error": "Send a video using the 'file' field."}), 400
        if not uploaded.filename or Path(uploaded.filename).suffix.lower() not in {
            ".mp4", ".mov", ".avi", ".mkv"
        }:
            return jsonify({"error": "Use an MP4, MOV, AVI, or MKV video."}), 400

        try:
            import cv2
        except ImportError:
            return jsonify({"error": "OpenCV is required for video processing."}), 503

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="pothole-", suffix=Path(uploaded.filename).suffix.lower(),
                dir=app.instance_path, delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                uploaded.save(temporary_file)

            capture = cv2.VideoCapture(str(temporary_path))
            if not capture.isOpened():
                capture.release()
                return jsonify({"error": "The uploaded video could not be opened."}), 400

            frames = []
            frame_index = 0
            try:
                while len(frames) < app.config["MAX_VIDEO_FRAMES"]:
                    success, frame = capture.read()
                    if not success:
                        break
                    if frame_index % app.config["VIDEO_FRAME_STRIDE"] == 0:
                        frames.append(process_frame(frame, "video-upload"))
                    frame_index += 1
            finally:
                capture.release()
        except ModelUnavailable as error:
            return jsonify({"error": str(error)}), 503
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        if not frames:
            return jsonify({"error": "No video frames could be processed."}), 400
        return jsonify({
            "processed_frames": len(frames),
            "alert": any(frame["alert"] for frame in frames),
            "frames": frames,
        })

    @app.get("/api/telemetry")
    def telemetry():
        with closing(sqlite3.connect(app.config["DATABASE_PATH"])) as connection:
            rows = connection.execute(
                """SELECT recorded_at, source, detection_count, alert, detections_json
                   FROM telemetry ORDER BY id DESC LIMIT 50"""
            ).fetchall()
        return jsonify([
            {
                "timestamp": row[0],
                "source": row[1],
                "detection_count": row[2],
                "alert": bool(row[3]),
                "detections": json.loads(row[4]),
            }
            for row in rows
        ])

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("POTHOLE_HOST", "127.0.0.1"),
        port=int(os.environ.get("POTHOLE_PORT", "5000")),
        debug=False,
    )

from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app import create_app


class FakeModel:
    names = {0: "pothole"}

    def predict(self, source, conf, verbose):
        box = SimpleNamespace(
            xyxy=[np.array([10.0, 12.0, 80.0, 90.0])],
            conf=[np.array(0.93)],
            cls=[np.array(0)],
        )
        return [SimpleNamespace(boxes=[box])]


class PotholeAppTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "telemetry.sqlite3"
        self.app = create_app(
            model=FakeModel(),
            image_decoder=lambda payload: np.zeros((100, 120, 3), dtype=np.uint8),
            settings={"TESTING": True, "DATABASE_PATH": str(database_path)},
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_image_detection_returns_boxes_and_alert(self):
        response = self.client.post(
            "/api/detect",
            data={"file": (BytesIO(b"image-bytes"), "road.jpg")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["alert"])
        self.assertEqual(body["source"], "image-upload")
        self.assertEqual(body["detections"][0]["class"], "pothole")
        self.assertEqual(body["detections"][0]["bbox"], [10.0, 12.0, 80.0, 90.0])

    def test_edge_camera_accepts_raw_jpeg_and_records_telemetry(self):
        response = self.client.post(
            "/api/edge/frame", data=b"jpeg-frame", content_type="image/jpeg"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["source"], "esp32-camera")
        events = self.client.get("/api/telemetry").get_json()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["detection_count"], 1)
        self.assertTrue(events[0]["alert"])

    def test_missing_image_is_a_client_error(self):
        response = self.client.post("/api/detect")

        self.assertEqual(response.status_code, 400)
        self.assertIn("file", response.get_json()["error"])

    def test_unreadable_image_is_rejected(self):
        app = create_app(
            model=FakeModel(),
            image_decoder=lambda payload: None,
            settings={
                "TESTING": True,
                "DATABASE_PATH": str(Path(self.temporary_directory.name) / "invalid.sqlite3"),
            },
        )
        response = app.test_client().post(
            "/api/edge/frame", data=b"not-an-image", content_type="image/jpeg"
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("readable image", response.get_json()["error"])

    def test_model_checkpoint_missing_returns_service_unavailable(self):
        app = create_app(
            settings={
                "TESTING": True,
                "MODEL_PATH": str(Path(self.temporary_directory.name) / "missing.pt"),
                "DATABASE_PATH": str(Path(self.temporary_directory.name) / "missing-model.sqlite3"),
            },
            image_decoder=lambda payload: np.zeros((10, 10, 3), dtype=np.uint8),
        )
        response = app.test_client().post(
            "/api/edge/frame", data=b"jpeg", content_type="image/jpeg"
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("checkpoint not found", response.get_json()["error"])

    def test_video_processing_samples_frames_and_records_source(self):
        class FakeCapture:
            def __init__(self, path):
                self.frames = iter([
                    (True, np.zeros((20, 30, 3), dtype=np.uint8)),
                    (True, np.zeros((20, 30, 3), dtype=np.uint8)),
                    (True, np.zeros((20, 30, 3), dtype=np.uint8)),
                    (False, None),
                ])

            def isOpened(self):
                return True

            def read(self):
                return next(self.frames)

            def release(self):
                pass

        app = create_app(
            model=FakeModel(),
            settings={
                "TESTING": True,
                "DATABASE_PATH": str(Path(self.temporary_directory.name) / "video.sqlite3"),
                "VIDEO_FRAME_STRIDE": 2,
                "MAX_VIDEO_FRAMES": 10,
            },
        )
        with patch.dict("sys.modules", {"cv2": SimpleNamespace(VideoCapture=FakeCapture)}):
            response = app.test_client().post(
                "/api/video",
                data={"file": (BytesIO(b"fake-video"), "road.avi")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["processed_frames"], 2)
        self.assertTrue(all(
            frame["source"] == "video-upload" for frame in response.get_json()["frames"]
        ))

    def test_telemetry_is_newest_first_and_valid_json(self):
        with patch("app._utc_now", side_effect=["2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"]):
            self.client.post("/api/edge/frame", data=b"first", content_type="image/jpeg")
            self.client.post("/api/edge/frame", data=b"second", content_type="image/jpeg")

        events = self.client.get("/api/telemetry").get_json()
        self.assertEqual(events[0]["timestamp"], "2026-01-02T00:00:00+00:00")
        self.assertEqual(events[0]["detections"][0]["class"], "pothole")


if __name__ == "__main__":
    unittest.main()

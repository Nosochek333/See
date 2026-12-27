import queue
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from engine.screen_capture import ScreenFrame
from engine.worker import CaptureWorker


class _HybridDetector:
    config = type(
        "Config",
        (),
        {
            "recognition_interval_ms": 200,
            "recognition_workers": 1,
            "pipeline_workers_per_stage": 1,
            "pipeline_queue_size": 2,
        },
    )()

    def __init__(self):
        self.lock = threading.Lock()
        self.recognition_calls = 0
        self.tracking_calls = 0
        self.reset_calls = 0

    def analyze(self, frame, executor=None):
        with self.lock:
            self.recognition_calls += 1
        return [], {
            "frame_shape": list(frame.shape),
            "masks": {},
            "candidates": [],
            "scene_profile": "test",
        }, {}

    def reset_tracking(self, frame, detections=None):
        with self.lock:
            self.reset_calls += 1

    def track_detections(self, frame, detections):
        with self.lock:
            self.tracking_calls += 1
        return list(detections), {
            "tracked_cards": len(detections),
            "lost_cards": 0,
            "scene_changed": False,
            "scene_change_ratio": 0.0,
        }


class HybridPipelineTests(unittest.TestCase):
    def test_tracking_updates_every_frame_while_full_recognition_is_rate_limited(self):
        stop_event = threading.Event()
        output = queue.Queue(maxsize=1)
        detector = _HybridDetector()
        frame_counter = {"value": 0}

        def fake_capture():
            frame_counter["value"] += 1
            frame = np.full(
                (48, 80, 3), frame_counter["value"] % 255, dtype=np.uint8
            )
            return ScreenFrame(frame, 0, 0)

        with patch("engine.worker.capture_screen", side_effect=fake_capture):
            worker = CaptureWorker(detector, 5, output, stop_event)
            worker.start()
            try:
                time.sleep(0.48)
            finally:
                stop_event.set()
                worker.join(timeout=3.0)

        self.assertFalse(worker.is_alive())
        self.assertGreaterEqual(frame_counter["value"], 20)
        self.assertGreater(detector.tracking_calls, detector.recognition_calls * 3)
        self.assertGreaterEqual(detector.recognition_calls, 2)
        self.assertLessEqual(detector.recognition_calls, 4)
        self.assertGreaterEqual(detector.reset_calls, 1)

        latest = output.get_nowait()
        self.assertEqual(latest.diagnostics["pipeline"]["mode"], "contour_tracking")
        self.assertIn("tracking_fps", latest.diagnostics["pipeline"])
        self.assertIn("full_recognition_interval_ms", latest.diagnostics["pipeline"])


if __name__ == "__main__":
    unittest.main()

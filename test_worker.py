import queue
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from engine.screen_capture import ScreenFrame
from engine.worker import CaptureWorker


class _EmptyDetector:
    def detect(self, frame):
        return []


class _DiagnosticDetector:
    def analyze(self, frame):
        return [], {"frame_shape": list(frame.shape), "candidates_before_dedup": 0}, {"otsu": np.zeros(frame.shape[:2], dtype=np.uint8)}


class WorkerTests(unittest.TestCase):
    def test_worker_publishes_detector_diagnostics_and_masks(self):
        stop_event = threading.Event()
        output = queue.Queue(maxsize=1)
        fake_frame = ScreenFrame(np.zeros((40, 60, 3), dtype=np.uint8), 0, 0)
        with patch("engine.worker.capture_screen", return_value=fake_frame):
            worker = CaptureWorker(_DiagnosticDetector(), 80, output, stop_event)
            worker.start()
            try:
                result = output.get(timeout=1.0)
                self.assertEqual(result.diagnostics["frame_shape"], [40, 60, 3])
                self.assertIn("otsu", result.debug_masks)
            finally:
                stop_event.set()
                worker.join(timeout=1.0)
            self.assertFalse(worker.is_alive())

    def test_paused_worker_does_not_capture_until_resumed(self):
        stop_event = threading.Event()
        output = queue.Queue(maxsize=1)
        captured = threading.Event()
        fake_frame = ScreenFrame(np.zeros((40, 60, 3), dtype=np.uint8), 0, 0)

        def fake_capture():
            captured.set()
            return fake_frame

        with patch("engine.worker.capture_screen", side_effect=fake_capture) as capture_mock:
            worker = CaptureWorker(_EmptyDetector(), 80, output, stop_event)
            worker.paused = True
            worker.start()
            try:
                time.sleep(0.20)
                self.assertEqual(capture_mock.call_count, 0)
                self.assertFalse(captured.is_set())

                worker.paused = False
                self.assertTrue(captured.wait(1.0), "worker did not resume screen capture")
                self.assertGreaterEqual(capture_mock.call_count, 1)
            finally:
                stop_event.set()
                worker.join(timeout=1.0)
            self.assertFalse(worker.is_alive())


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

import numpy as np

from engine import screen_capture


class _FakeCamera:
    def __init__(self, frame):
        self.frame = frame

    def grab(self):
        return self.frame


class ScreenCaptureTests(unittest.TestCase):
    def test_dxcam_owned_frame_is_not_copied_a_second_time(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        camera = _FakeCamera(frame)

        with (
            patch.object(screen_capture.sys, "platform", "win32"),
            patch.object(screen_capture, "initialize_screen_capture"),
            patch.object(screen_capture, "_DX_CAMERA", camera),
            patch.object(screen_capture, "_DX_ORIGIN", (12, -5)),
        ):
            captured = screen_capture.capture_screen()

        self.assertIsNotNone(captured)
        self.assertIs(captured.bgr, frame)
        self.assertEqual((captured.origin_x, captured.origin_y), (12, -5))


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from engine.overlay import OverlayApp
from engine.worker import WorkerResult


class DebugExportTests(unittest.TestCase):
    def test_f9_bundle_contains_frame_masks_candidates_and_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            candidate = {
                "mask": "otsu",
                "bbox": [30, 20, 90, 100],
                "quad": [[30, 20], [90, 20], [90, 100], [30, 100]],
                "status": "selected_for_recognition",
                "ratio": 0.75,
                "fill": 0.9,
            }
            fan_candidate = {
                "mask": "fan-index",
                "bbox": [45, 28, 95, 55],
                "quad": [[45, 28], [95, 28], [95, 55], [45, 55]],
                "status": "selected_for_recognition",
                "recognition_status": "recognized",
                "recognized_rank": "A",
                "recognized_suit": "H",
                "confidence": 0.9,
                "rank_component_bbox": [48, 30, 60, 48],
                "suit_component_bbox": [72, 30, 88, 48],
            }
            diagnostics = {
                "frame_shape": [120, 160, 3],
                "working_shape": [120, 160],
                "scale": 1.0,
                "processing_width": 1100,
                "min_card_area_working_px": 1800,
                "max_card_area_working_px": 5000,
                "candidates_before_dedup": 1,
                "candidates_after_dedup": 1,
                "candidates": [candidate, fan_candidate],
                "fan_index": {"components": 2, "pair_candidates": 1, "accepted": 1},
                "masks": {"otsu": {"contours_total": 1, "contours_examined": 1, "passed_geometry": 1}},
            }
            app = OverlayApp.__new__(OverlayApp)
            app.config = SimpleNamespace(debug_directory=temp_dir)
            app.latest = WorkerResult(
                detections=[],
                frame=frame,
                origin_x=0,
                origin_y=0,
                fps=4.0,
                diagnostics=diagnostics,
                debug_masks={
                    "working_frame": frame,
                    "otsu": np.zeros((120, 160), dtype=np.uint8),
                },
            )

            app._save_debug()

            bundles = list(Path(temp_dir).glob("diagnostics_*"))
            self.assertEqual(len(bundles), 1)
            bundle = bundles[0]
            for filename in ("screen.png", "working_frame.png", "candidates.png", "mask_otsu.png", "candidate_01_otsu.png", "warped_candidate_01.png", "candidate_02_fan-index.png", "fan_02_rank.png", "fan_02_suit.png", "diagnostics.json", "report.txt"):
                self.assertTrue((bundle / filename).is_file(), filename)
            payload = json.loads((bundle / "diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["diagnostics"]["candidates_before_dedup"], 1)
            report_text = (bundle / "report.txt").read_text(encoding="utf-8")
            self.assertIn("Поиск перекрытых карт в руке", report_text)


if __name__ == "__main__":
    unittest.main()

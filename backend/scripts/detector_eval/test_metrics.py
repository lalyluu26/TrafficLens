"""Small deterministic checks for the metrics used by the exported notebook; no inference."""

import json
import tempfile
import unittest
from pathlib import Path

from evaluate_yolov8n import ap50, ignored, load_sequence, match, score, summarize
from prepare_kaggle import notebook


class MetricsTest(unittest.TestCase):
    def test_duplicate_detection_cannot_match_a_vehicle_twice(self):
        gt = [{"box": (0, 0, 10, 10)}]
        pred = [{"box": (0, 0, 10, 10), "confidence": confidence} for confidence in (0.2, 0.9)]
        self.assertEqual(match(pred, gt), [(0.9, True), (0.2, False)])

    def test_ap_and_operating_point_are_distinct(self):
        pairs = [(0.9, True), (0.8, False), (0.2, True)]
        row = summarize(pairs, 2, 0.25)
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 1, 1))
        self.assertEqual(row["precision"], 0.5)
        self.assertEqual(row["recall"], 0.5)
        self.assertAlmostEqual(row["ap50"], 5 / 6)
        self.assertIsNone(ap50([], 0))
        self.assertEqual(ap50([], 2), 0)

    def test_ignored_region_uses_prediction_area_not_iou(self):
        self.assertTrue(ignored((0, 0, 2, 2), [(0, 0, 100, 100)]))
        self.assertTrue(ignored((0, 0, 10, 10), [(0, 0, 5, 10)]))
        self.assertFalse(ignored((0, 0, 10, 10), [(0, 0, 4, 10)]))

    def test_wrong_class_fails_class_metric_but_matches_vehicle(self):
        frames = [{"sequence": "A", "targets": [{"id": 1, "class": "car", "box": (0, 0, 10, 10)}],
                   "predictions": [{"class": "truck", "confidence": 0.9, "box": (0, 0, 10, 10)}]}]
        rows, _ = score(frames, 0.25)
        rows = {r["class"]: r for r in rows if r["scope"] == "all"}
        self.assertEqual(rows["car"]["fn"], 1)
        self.assertEqual(rows["truck"]["fp"], 1)
        self.assertIsNone(rows["truck"]["ap50"])
        self.assertEqual(rows["vehicle"]["ap50"], 1)

    def test_class_subset_removes_out_of_scope_gt_from_vehicle_denominator(self):
        frames = [{"sequence": "A", "targets": [
            {"id": 1, "class": "car", "box": (0, 0, 10, 10)},
            {"id": 2, "class": "truck", "box": (20, 20, 30, 30)}],
            "predictions": [{"class": "car", "confidence": 0.9, "box": (0, 0, 10, 10)},
                            {"class": "truck", "confidence": 0.8, "box": (20, 20, 30, 30)}]}]
        rows, _ = score(frames, 0.25, ("car", "bus"))
        rows = {r["class"]: r for r in rows if r["scope"] == "all"}
        self.assertNotIn("truck", rows)
        self.assertEqual(rows["vehicle"]["gt_boxes"], 1)
        self.assertEqual(rows["vehicle"]["predictions_at_operating_conf"], 1)
        self.assertEqual(rows["vehicle"]["ap50"], 1)

    def test_excluding_truck_does_not_erase_a_wrong_bus_prediction(self):
        frames = [{"sequence": "A", "targets": [
            {"id": 1, "class": "truck", "box": (0, 0, 10, 10)}],
            "predictions": [{"class": "bus", "confidence": 0.9, "box": (0, 0, 10, 10)}]}]
        rows, _ = score(frames, 0.25, ("car", "bus"))
        bus = next(row for row in rows if row["scope"] == "all" and row["class"] == "bus")
        self.assertEqual(bus["fp"], 1)
        self.assertIsNone(bus["ap50"])

    def test_missing_frame_stops_evaluation_instead_of_changing_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "MVI_20011"
            folder.mkdir()
            xml = folder / "MVI_20011.xml"
            xml.write_text('<sequence name="MVI_20011"><frame num="1"><target_list/></frame></sequence>')
            with self.assertRaisesRegex(ValueError, "frame IDs differ"):
                load_sequence(folder)
            (folder / "img00001.jpg").touch()
            self.assertEqual(len(load_sequence(folder)[2]), 1)

    def test_notebook_code_cells_compile(self):
        document = json.loads(json.dumps(notebook()))
        for index, cell in enumerate(document["cells"]):
            source = "".join(cell["source"])
            if cell["cell_type"] != "code":
                continue
            if source.startswith("%%writefile"):
                source = source.split("\n", 1)[1]
            compile(source, f"notebook-cell-{index}", "exec")


if __name__ == "__main__":
    unittest.main()

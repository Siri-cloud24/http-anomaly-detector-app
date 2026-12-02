import tempfile
import unittest
from pathlib import Path

import pandas as pd

from anomaly_detector import build_feature_frame, fit_detector, predict_anomalies
from read_http_logs import read_http_logs


class AnomalyDetectorTests(unittest.TestCase):
    def setUp(self):
        normal = {
            "timestamp": pd.to_datetime(
                ["2026-12-01 10:00:00"] * 20
            ).tz_localize("UTC"),
            "status": [200] * 20,
            "bytes_sent": [500] * 20,
            "path": ["/api/accounts"] * 20,
            "method": ["GET"] * 20,
            "http_version": ["HTTP/1.1"] * 20,
        }
        self.normal_logs = pd.DataFrame(normal)

    def test_feature_frame_has_expected_columns(self):
        features = build_feature_frame(self.normal_logs)
        self.assertEqual(
            set(features.columns),
            {"status", "bytes_sent", "hour", "path_length", "path_depth",
             "method", "http_version"},
        )
        self.assertEqual(features["hour"].min(), 10)

    def test_detector_finds_distinct_request(self):
        unusual = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-12-01 03:00:00"]).tz_localize(
                    "UTC"
                ),
                "status": [500],
                "bytes_sent": [50000],
                "path": ["/private/admin/export"],
                "method": ["POST"],
                "http_version": ["HTTP/2.0"],
            }
        )
        training = pd.concat([self.normal_logs, unusual], ignore_index=True)
        pipeline, scored = fit_detector(training, contamination=0.05)

        prediction = predict_anomalies(pipeline, unusual)
        self.assertTrue(prediction["is_anomaly"].iloc[0])
        self.assertEqual(len(scored), 21)

    def test_empty_logs_raise_clear_error(self):
        with self.assertRaisesRegex(ValueError, "empty log"):
            fit_detector(pd.DataFrame())

    def test_combined_log_reader_parses_fields(self):
        text = (
            '192.0.2.1 - alice [01/Dec/2026:11:10:00 -0500] '
            '"GET /login HTTP/1.1" 200 512 "-" '
            '"Example Browser/1.0 (desktop)"\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "access.log"
            log_path.write_text(text, encoding="utf-8")
            logs = read_http_logs(log_path)

        self.assertEqual(len(logs), 1)
        self.assertEqual(logs.loc[0, "method"], "GET")
        self.assertEqual(logs.loc[0, "path"], "/login")
        self.assertEqual(logs.loc[0, "status"], 200)


if __name__ == "__main__":
    unittest.main()

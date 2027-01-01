"""Tests for JSON compatibility of dataset responses without a running server."""
import json
import unittest
from unittest.mock import patch

import pandas as pd

from backend.app import app, dataframe_to_json


def reject_non_json_constant(value):
    raise ValueError(f"Non-standard JSON numeric constant: {value}")


def strict_json(response):
    return json.loads(response.data, parse_constant=reject_non_json_constant)


class DatasetResponseTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_committed_raw_dataset_is_strict_json(self):
        response = self.client.get("/api/data/raw")
        self.assertEqual(response.status_code, 200)
        payload = strict_json(response)
        self.assertEqual(payload["total_rows"], 1000)
        self.assertEqual(len(payload["data"]), 100)
        raw = pd.read_csv("dataset/raw_data.csv").head(100)
        missing = raw.isna()
        self.assertGreater(missing.sum().sum(), 0)
        for row, mask in zip(payload["data"], missing.to_dict("records")):
            for key, is_missing in mask.items():
                if is_missing:
                    self.assertIsNone(row[key])

    def test_nonfinite_values_are_null_and_finite_values_preserved(self):
        frame = pd.DataFrame({
            "average_speed": [float("nan"), float("inf"), -float("inf"), 12.345678901234567],
            "road_name": ["A", None, "B", "C"],
            "vehicle_count": [0, 2, 3, 4],
        })
        original = frame.copy(deep=True)
        with patch("backend.app.load_csv", return_value=frame):
            response = self.client.get("/api/data/raw")
        self.assertEqual(response.status_code, 200)
        data = strict_json(response)["data"]
        self.assertEqual(data, [
            {"average_speed": None, "road_name": "A", "vehicle_count": 0},
            {"average_speed": None, "road_name": None, "vehicle_count": 2},
            {"average_speed": None, "road_name": "B", "vehicle_count": 3},
            {"average_speed": 12.345678901234567, "road_name": "C", "vehicle_count": 4},
        ])
        pd.testing.assert_frame_equal(frame, original)

    def test_helper_keeps_limit_and_empty_schema(self):
        frame = pd.DataFrame({"value": [1, 2, 3]})
        self.assertEqual(dataframe_to_json(frame, limit=2), [{"value": 1}, {"value": 2}])
        self.assertEqual(dataframe_to_json(frame.iloc[:0]), [])

    def test_existing_successful_dataset_endpoints(self):
        for endpoint in ("/api/data/clean", "/api/data/final", "/api/prediction",
                         "/api/anomaly", "/api/clustering"):
            with self.subTest(endpoint=endpoint):
                response = self.client.get(endpoint)
                self.assertEqual(response.status_code, 200)
                payload = strict_json(response)
                self.assertIsInstance(payload["data"], list)
                self.assertLessEqual(len(payload["data"]), 100)

    def test_existing_summary_and_visualization_are_strict_json(self):
        for endpoint, key in (("/api/summary", "summary"),
                              ("/api/visualization", "visualization_data")):
            with self.subTest(endpoint=endpoint):
                response = self.client.get(endpoint)
                self.assertEqual(response.status_code, 200)
                self.assertIn(key, strict_json(response))

    def test_summary_of_empty_dataset(self):
        frame = pd.DataFrame(columns=[
            "vehicle_count", "average_speed", "predicted_congestion",
            "anomaly_label", "road_name",
        ])
        with patch("backend.app.load_csv", return_value=frame):
            response = self.client.get("/api/summary")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(strict_json(response)["summary"], {
            "total_vehicles": 0,
            "average_speed": None,
            "average_predicted_congestion": None,
            "total_anomaly": 0,
            "most_congested_road": None,
        })

    def test_summary_ignores_nonfinite_readings(self):
        frame = pd.DataFrame({
            "vehicle_count": [10, float("inf"), 20, float("nan")],
            "average_speed": [30, float("-inf"), 40, float("nan")],
            "predicted_congestion": [12, float("inf"), 24, float("nan")],
            "anomaly_label": ["Normal", "Anomaly", "Normal", "Normal"],
            "road_name": ["A", "C", "B", "D"],
        })
        original = frame.copy(deep=True)
        with patch("backend.app.load_csv", return_value=frame):
            response = self.client.get("/api/summary")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(strict_json(response)["summary"], {
            "total_vehicles": 30,
            "average_speed": 35.0,
            "average_predicted_congestion": 18.0,
            "total_anomaly": 1,
            "most_congested_road": "B",
        })
        pd.testing.assert_frame_equal(frame, original)

    def test_summary_without_valid_congestion_or_road(self):
        frame = pd.DataFrame({
            "vehicle_count": [4, 6],
            "average_speed": [20, 40],
            "predicted_congestion": [float("nan"), float("-inf")],
            "anomaly_label": ["Normal", "Normal"],
            "road_name": ["A", None],
        })
        with patch("backend.app.load_csv", return_value=frame):
            response = self.client.get("/api/summary")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(strict_json(response)["summary"], {
            "total_vehicles": 10,
            "average_speed": 30.0,
            "average_predicted_congestion": None,
            "total_anomaly": 0,
            "most_congested_road": None,
        })

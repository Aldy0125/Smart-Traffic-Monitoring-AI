"""Run the traffic preprocessing pipeline against isolated CSV fixtures."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_pipeline import preprocessing


class NumericPreprocessingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.input = root / "raw.csv"
        self.output = root / "clean.csv"
        for name, path in [("INPUT_FILE", self.input), ("OUTPUT_FILE", self.output)]:
            context = patch.object(preprocessing, name, path)
            context.start()
            self.addCleanup(context.stop)

    def fixture(self):
        raw = pd.read_csv("dataset/raw_data.csv").dropna().head(3).copy()
        self.assertEqual(len(raw), 3)
        raw["car_count"] = [10, 20, 30]
        raw["average_speed"] = [20, 40, 30]
        return raw

    def run_pipeline(self, frame):
        frame.to_csv(self.input, index=False)
        with redirect_stdout(io.StringIO()):
            preprocessing.preprocess_data()
        return pd.read_csv(self.output)

    def test_nonfinite_and_non_numeric_readings_use_finite_median(self):
        frame = pd.DataFrame({"reading": [10, float("inf"), "bad", -float("inf"), None, 30]})
        result = preprocessing.clean_numeric_column(frame, "reading")
        self.assertEqual(result["reading"].tolist(), [10, 20, 20, 20, 20, 30])

    def test_completely_invalid_required_column_is_rejected_before_output(self):
        frame = self.fixture()
        frame["average_speed"] = [float("inf"), -float("inf"), None]
        self.output.write_text("previous output", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "average_speed"):
            self.run_pipeline(frame)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous output")

    def test_pipeline_imputes_infinite_counts_and_recomputes_total(self):
        frame = self.fixture()
        frame["car_count"] = [10, float("inf"), 30]
        frame["average_speed"] = [20, -float("inf"), 40]
        frame["vehicle_count"] = [None, None, None]
        result = self.run_pipeline(frame)
        self.assertEqual(result["car_count"].tolist(), [10, 20, 30])
        self.assertEqual(result["average_speed"].tolist(), [20, 30, 40])
        expected = result[["car_count", "motorcycle_count", "bus_count", "truck_count"]].sum(axis=1)
        pd.testing.assert_series_equal(result["vehicle_count"], expected, check_names=False)
        self.assertTrue(np.isfinite(result.select_dtypes(include="number")).all().all())

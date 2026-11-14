"""
Unit Tests for Phase 2: Dataset Inspection, Profiling, and Quality Auditing.
Validates loading integrity, row counts, zero-encodings, missingness, and non-modification.
"""

import unittest
import os
import pandas as pd
import numpy as np
from scripts.profile_datasets import (
    load_raw_cohorts,
    generate_dataset_profile,
    generate_feature_availability_matrix,
    CANDIDATE_FEATURES,
    COHORTS
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")


class TestDatasetProfiling(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.raw_data = load_raw_cohorts()

    def test_all_four_cohorts_loaded(self):
        self.assertEqual(len(self.raw_data), 4)
        self.assertIn("Cleveland", self.raw_data)
        self.assertIn("Hungarian", self.raw_data)
        self.assertIn("Zurich", self.raw_data)
        self.assertIn("VA Long Beach", self.raw_data)

    def test_exact_row_and_column_counts(self):
        expected_shapes = {
            "Cleveland": (303, 14),
            "Hungarian": (294, 14),
            "Zurich": (123, 14),
            "VA Long Beach": (200, 14)
        }
        for name, shape in expected_shapes.items():
            self.assertEqual(
                self.raw_data[name].shape,
                shape,
                f"Cohort {name} shape mismatch: expected {shape}, got {self.raw_data[name].shape}"
            )

    def test_target_presence_and_distribution(self):
        for name, df in self.raw_data.items():
            self.assertIn("target", df.columns)
            target = df["target"]
            self.assertTrue(target.notnull().all())
            self.assertTrue((target >= 0).all())

        # Exact target positive / negative counts
        self.assertEqual(int((self.raw_data["Cleveland"]["target"] > 0).sum()), 139)
        self.assertEqual(int((self.raw_data["Cleveland"]["target"] == 0).sum()), 164)
        self.assertEqual(int((self.raw_data["Hungarian"]["target"] > 0).sum()), 106)
        self.assertEqual(int((self.raw_data["Hungarian"]["target"] == 0).sum()), 188)
        self.assertEqual(int((self.raw_data["Zurich"]["target"] > 0).sum()), 115)
        self.assertEqual(int((self.raw_data["Zurich"]["target"] == 0).sum()), 8)
        self.assertEqual(int((self.raw_data["VA Long Beach"]["target"] > 0).sum()), 149)
        self.assertEqual(int((self.raw_data["VA Long Beach"]["target"] == 0).sum()), 51)

    def test_zero_value_encodings_audit(self):
        # Zurich: 100% chol == 0
        zurich_chol = self.raw_data["Zurich"]["chol"]
        self.assertEqual(int((zurich_chol == 0).sum()), 123)

        # VA Long Beach: 49 records chol == 0, 1 record trestbps == 0
        va_chol = self.raw_data["VA Long Beach"]["chol"]
        self.assertEqual(int((va_chol == 0).sum()), 49)

        va_trestbps = self.raw_data["VA Long Beach"]["trestbps"]
        self.assertEqual(int((va_trestbps == 0).sum()), 1)

        # Cleveland and Hungarian have NO zero cholesterol
        self.assertEqual(int((self.raw_data["Cleveland"]["chol"] == 0).sum()), 0)
        self.assertEqual(int((self.raw_data["Hungarian"]["chol"] == 0).sum()), 0)

    def test_duplicate_row_detection(self):
        self.assertEqual(int(self.raw_data["Cleveland"].duplicated().sum()), 0)
        self.assertEqual(int(self.raw_data["Hungarian"].duplicated().sum()), 1)
        self.assertEqual(int(self.raw_data["Zurich"].duplicated().sum()), 0)
        self.assertEqual(int(self.raw_data["VA Long Beach"].duplicated().sum()), 1)

    def test_raw_files_unmodified_on_disk(self):
        """Verifies raw CSV files on disk maintain pristine sizes and line counts."""
        expected_line_counts = {
            "cleveland_raw.csv": 304, # header + 303 rows
            "hungarian_raw.csv": 295, # header + 294 rows
            "zurich_raw.csv": 124,    # header + 123 rows
            "va_raw.csv": 201         # header + 200 rows
        }
        for fname, lines in expected_line_counts.items():
            fpath = os.path.join(DATA_RAW_DIR, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                actual_lines = len(f.readlines())
            self.assertEqual(
                actual_lines,
                lines,
                f"Raw file {fname} was modified! Expected {lines} lines, got {actual_lines}"
            )

    def test_feature_availability_schema(self):
        matrix_df = generate_feature_availability_matrix(self.raw_data)
        self.assertEqual(len(matrix_df), len(CANDIDATE_FEATURES))
        for col in ["Feature", "Clinical Meaning", "Cleveland", "Hungarian", "Zurich", "VA Long Beach", "Recommended Harmonization"]:
            self.assertIn(col, matrix_df.columns)


if __name__ == "__main__":
    unittest.main()

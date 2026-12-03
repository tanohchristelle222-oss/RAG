
import unittest
import numpy as np
import pandas as pd

from app.data_loader import (
    load_resources,
    extract_unique_values,
    load_allowed_values
)


class TestDataLoader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df, cls.embeddings, cls.model = load_resources()

    def test_dataframe_type(self):
        self.assertIsInstance(self.df, pd.DataFrame)

    def test_dataset_not_empty(self):
        self.assertFalse(self.df.empty)

    def test_perfume_count(self):
        self.assertEqual(len(self.df), 1479)

    def test_embeddings_type(self):
        self.assertIsInstance(self.embeddings, np.ndarray)

    def test_embeddings_shape(self):
        self.assertEqual(self.embeddings.shape, (1479, 384))

    def test_data_embeddings_consistency(self):
        self.assertEqual(len(self.df), len(self.embeddings))

    def test_embeddings_valid_values(self):
        self.assertTrue(np.isfinite(self.embeddings).all())

    def test_model_loaded(self):
        self.assertIsNotNone(self.model)
        self.assertTrue(callable(self.model.encode))

    def test_required_columns(self):
        required_columns = [
            "name",
            "description",
            "family",
            "character",
            "seasons",
            "times_of_day",
            "notes",
            "top_notes",
            "heart_notes",
            "base_notes"
        ]

        for column in required_columns:
            with self.subTest(column=column):
                self.assertIn(column, self.df.columns)

    def test_extract_unique_values(self):
        values = extract_unique_values("character")

        self.assertIsInstance(values, list)
        self.assertGreater(len(values), 0)
        self.assertEqual(values, sorted(set(values)))

    def test_allowed_values_keys(self):
        allowed_values = load_allowed_values()

        expected_keys = {
            "characters",
            "seasons",
            "times_of_day",
            "notes"
        }

        self.assertEqual(
            set(allowed_values.keys()),
            expected_keys
        )

    def test_allowed_values_not_empty(self):
        allowed_values = load_allowed_values()

        for key, values in allowed_values.items():
            with self.subTest(key=key):
                self.assertIsInstance(values, list)
                self.assertGreater(len(values), 0)

    def test_allowed_values_count(self):
        allowed_values = load_allowed_values()

        self.assertEqual(len(allowed_values["characters"]), 21)
        self.assertEqual(len(allowed_values["seasons"]), 4)
        self.assertEqual(len(allowed_values["times_of_day"]), 3)
        self.assertEqual(len(allowed_values["notes"]), 420)

    def test_resources_cache(self):
        first = load_resources()
        second = load_resources()

        self.assertIs(first, second)

    def test_allowed_values_cache(self):
        first = load_allowed_values()
        second = load_allowed_values()

        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()

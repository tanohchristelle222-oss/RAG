
import unittest
import pandas as pd
import numpy as np

from unittest.mock import patch

from app.retrieval import (
    filter_perfumes,
    calculate_criteria_score,
    recommend_perfumes_hybrid
)


def empty_criteria():
    return {
        "characters": [],
        "seasons": [],
        "times_of_day": [],
        "required_notes": [],
        "excluded_notes": []
    }


def create_test_dataset():
    return pd.DataFrame([
        {
            "name": "Perfume A",
            "character": ["fresh"],
            "seasons": ["summer"],
            "times_of_day": ["day"],
            "notes": ["lemon", "bergamot"]
        },
        {
            "name": "Perfume B",
            "character": ["sweet"],
            "seasons": ["winter"],
            "times_of_day": ["night"],
            "notes": ["vanilla", "amber"]
        },
        {
            "name": "Perfume C",
            "character": ["fresh", "floral"],
            "seasons": ["spring", "summer"],
            "times_of_day": ["day"],
            "notes": ["rose", "vanilla"]
        }
    ])


class TestFilterPerfumes(unittest.TestCase):

    def setUp(self):
        self.df = create_test_dataset()

    def test_no_excluded_notes(self):
        results = filter_perfumes(
            self.df,
            empty_criteria()
        )

        self.assertEqual(len(results), 3)

    def test_exclude_single_note(self):
        criteria = empty_criteria()
        criteria["excluded_notes"] = ["vanilla"]

        results = filter_perfumes(self.df, criteria)

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results["name"].tolist(),
            ["Perfume A"]
        )

    def test_exclude_multiple_notes(self):
        criteria = empty_criteria()
        criteria["excluded_notes"] = [
            "lemon",
            "vanilla"
        ]

        results = filter_perfumes(self.df, criteria)

        self.assertTrue(results.empty)

    def test_unknown_excluded_note(self):
        criteria = empty_criteria()
        criteria["excluded_notes"] = ["unknown_note"]

        results = filter_perfumes(self.df, criteria)

        self.assertEqual(len(results), 3)

    def test_original_dataframe_unchanged(self):
        original = self.df.copy(deep=True)

        criteria = empty_criteria()
        criteria["excluded_notes"] = ["vanilla"]

        filter_perfumes(self.df, criteria)

        pd.testing.assert_frame_equal(
            self.df,
            original
        )


class TestCriteriaScore(unittest.TestCase):

    def setUp(self):
        self.row = create_test_dataset().iloc[0]

    def test_no_preferences(self):
        score = calculate_criteria_score(
            self.row,
            empty_criteria()
        )

        self.assertEqual(score, 0.0)

    def test_full_match(self):
        criteria = empty_criteria()
        criteria["characters"] = ["fresh"]
        criteria["seasons"] = ["summer"]
        criteria["times_of_day"] = ["day"]
        criteria["required_notes"] = ["lemon"]

        score = calculate_criteria_score(
            self.row,
            criteria
        )

        self.assertEqual(score, 1.0)

    def test_no_match(self):
        criteria = empty_criteria()
        criteria["characters"] = ["sweet"]
        criteria["seasons"] = ["winter"]

        score = calculate_criteria_score(
            self.row,
            criteria
        )

        self.assertEqual(score, 0.0)

    def test_partial_match(self):
        criteria = empty_criteria()
        criteria["characters"] = ["fresh"]
        criteria["seasons"] = ["winter"]

        score = calculate_criteria_score(
            self.row,
            criteria
        )

        self.assertEqual(score, 0.5)

    def test_multiple_required_notes(self):
        criteria = empty_criteria()
        criteria["required_notes"] = [
            "lemon",
            "bergamot",
            "vanilla"
        ]

        score = calculate_criteria_score(
            self.row,
            criteria
        )

        self.assertAlmostEqual(score, 2 / 3)

    def test_excluded_notes_not_scored(self):
        criteria = empty_criteria()
        criteria["characters"] = ["fresh"]
        criteria["excluded_notes"] = ["vanilla"]

        score = calculate_criteria_score(
            self.row,
            criteria
        )

        self.assertEqual(score, 1.0)


class TestHybridSearch(unittest.TestCase):

    def setUp(self):
        self.df = create_test_dataset()

        self.embeddings = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.8]
        ])

        df_patch = patch(
            "app.retrieval.df",
            self.df
        )

        embeddings_patch = patch(
            "app.retrieval.perfume_embeddings",
            self.embeddings
        )

        model_patch = patch(
            "app.retrieval.model"
        )

        df_patch.start()
        self.addCleanup(df_patch.stop)

        embeddings_patch.start()
        self.addCleanup(embeddings_patch.stop)

        self.mock_model = model_patch.start()
        self.addCleanup(model_patch.stop)

        self.mock_model.encode.return_value = np.array(
            [1.0, 0.0]
        )

    def test_top_k(self):
        results = recommend_perfumes_hybrid(
            "Un parfum frais",
            empty_criteria(),
            top_k=2
        )

        self.assertEqual(len(results), 2)

    def test_semantic_similarity(self):
        results = recommend_perfumes_hybrid(
            "Un parfum frais",
            empty_criteria(),
            top_k=3
        ).set_index("name")

        self.assertAlmostEqual(
            results.loc["Perfume A", "semantic_score"],
            1.0
        )

        self.assertAlmostEqual(
            results.loc["Perfume B", "semantic_score"],
            0.0
        )

        self.assertAlmostEqual(
            results.loc["Perfume C", "semantic_score"],
            0.6
        )

    def test_semantic_only_search(self):
        results = recommend_perfumes_hybrid(
            "Un souvenir de vacances",
            empty_criteria(),
            top_k=3
        )

        np.testing.assert_allclose(
            results["hybrid_score"],
            results["semantic_score"]
        )

    def test_hybrid_score_formula(self):
        criteria = empty_criteria()
        criteria["characters"] = ["fresh"]

        results = recommend_perfumes_hybrid(
            "Un parfum frais",
            criteria,
            top_k=3,
            semantic_weight=0.4
        )

        expected_scores = (
            0.4 * results["semantic_score"]
            + 0.6 * results["criteria_score"]
        )

        np.testing.assert_allclose(
            results["hybrid_score"],
            expected_scores
        )

    def test_results_sorted(self):
        results = recommend_perfumes_hybrid(
            "Un parfum frais",
            empty_criteria(),
            top_k=3
        )

        self.assertTrue(
            results["hybrid_score"]
            .is_monotonic_decreasing
        )

        self.assertEqual(
            results["name"].tolist(),
            ["Perfume A", "Perfume C", "Perfume B"]
        )

    def test_excluded_notes_respected(self):
        criteria = empty_criteria()
        criteria["excluded_notes"] = ["vanilla"]

        results = recommend_perfumes_hybrid(
            "Un parfum sans vanille",
            criteria
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results["name"].tolist(),
            ["Perfume A"]
        )

    def test_no_results(self):
        criteria = empty_criteria()
        criteria["excluded_notes"] = [
            "lemon",
            "vanilla"
        ]

        results = recommend_perfumes_hybrid(
            "Un parfum",
            criteria
        )

        self.assertTrue(results.empty)
        self.mock_model.encode.assert_not_called()

    def test_semantic_weight_zero(self):
        criteria = empty_criteria()
        criteria["characters"] = ["fresh"]

        results = recommend_perfumes_hybrid(
            "Un parfum frais",
            criteria,
            semantic_weight=0.0
        )

        np.testing.assert_allclose(
            results["hybrid_score"],
            results["criteria_score"]
        )

    def test_semantic_weight_one(self):
        criteria = empty_criteria()
        criteria["characters"] = ["fresh"]

        results = recommend_perfumes_hybrid(
            "Un parfum frais",
            criteria,
            semantic_weight=1.0
        )

        np.testing.assert_allclose(
            results["hybrid_score"],
            results["semantic_score"]
        )

    def test_score_columns_present(self):
        results = recommend_perfumes_hybrid(
            "Un parfum frais",
            empty_criteria()
        )

        for column in [
            "criteria_score",
            "semantic_score",
            "hybrid_score"
        ]:
            with self.subTest(column=column):
                self.assertIn(column, results.columns)

    def test_semantic_scores_after_filtering(self):
        criteria = empty_criteria()
        criteria["excluded_notes"] = ["lemon"]

        results = recommend_perfumes_hybrid(
            "Un parfum",
            criteria
        ).set_index("name")

        self.assertNotIn("Perfume A", results.index)

        self.assertAlmostEqual(
            results.loc["Perfume B", "semantic_score"],
            0.0
        )

        self.assertAlmostEqual(
            results.loc["Perfume C", "semantic_score"],
            0.6
        )


if __name__ == "__main__":
    unittest.main()

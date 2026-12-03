
import unittest
import pandas as pd

from unittest.mock import patch

from app.pipeline import (
    retrieve_perfumes,
    rag_pipeline
)

from app.config import (
    DEFAULT_TOP_K,
    DEFAULT_SEMANTIC_WEIGHT
)


class TestPipeline(unittest.TestCase):

    def setUp(self):
        self.query = "Un parfum frais pour l'été"

        self.criteria = {
            "characters": ["fresh"],
            "seasons": ["summer"],
            "times_of_day": [],
            "required_notes": [],
            "excluded_notes": []
        }

        self.invalid_criteria = {
            "characters": ["unknown_character"],
            "seasons": [],
            "times_of_day": [],
            "required_notes": [],
            "excluded_notes": []
        }

        self.extraction = {
            "raw_criteria": {
                **self.criteria,
                "characters": [
                    "fresh",
                    "unknown_character"
                ]
            },
            "valid_criteria": self.criteria,
            "invalid_criteria": self.invalid_criteria,
            "execution_time": 0.1
        }

        self.recommendations = pd.DataFrame([
            {"name": "Perfume A"},
            {"name": "Perfume B"}
        ])

        self.answer = (
            "Nous vous recommandons Perfume A "
            "et Perfume B."
        )

    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_retrieve_perfumes(
        self, mock_extract, mock_recommend
    ):
        mock_extract.return_value = self.extraction
        mock_recommend.return_value = self.recommendations

        result = retrieve_perfumes(self.query)

        self.assertEqual(result["query"], self.query)
        self.assertEqual(result["criteria"], self.criteria)

        self.assertEqual(
            result["invalid_criteria"],
            self.invalid_criteria
        )

        pd.testing.assert_frame_equal(
            result["recommendations"],
            self.recommendations
        )

        self.assertGreaterEqual(
            result["execution_time"], 0
        )

    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_only_valid_criteria_used(
        self, mock_extract, mock_recommend
    ):
        mock_extract.return_value = self.extraction
        mock_recommend.return_value = self.recommendations

        retrieve_perfumes(self.query)

        mock_extract.assert_called_once_with(self.query)

        mock_recommend.assert_called_once_with(
            query=self.query,
            criteria=self.criteria,
            top_k=DEFAULT_TOP_K,
            semantic_weight=DEFAULT_SEMANTIC_WEIGHT
        )

    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_custom_parameters(
        self, mock_extract, mock_recommend
    ):
        mock_extract.return_value = self.extraction
        mock_recommend.return_value = self.recommendations

        retrieve_perfumes(
            self.query,
            top_k=10,
            semantic_weight=0.7
        )

        mock_recommend.assert_called_once_with(
            query=self.query,
            criteria=self.criteria,
            top_k=10,
            semantic_weight=0.7
        )

    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_empty_recommendations(
        self, mock_extract, mock_recommend
    ):
        mock_extract.return_value = self.extraction
        mock_recommend.return_value = pd.DataFrame()

        result = retrieve_perfumes(self.query)

        self.assertTrue(
            result["recommendations"].empty
        )

    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_extraction_error(
        self, mock_extract, mock_recommend
    ):
        mock_extract.side_effect = ValueError(
            "JSON invalide"
        )

        with self.assertRaisesRegex(
            ValueError, "JSON invalide"
        ):
            retrieve_perfumes(self.query)

        mock_recommend.assert_not_called()

    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_retrieval_error(
        self, mock_extract, mock_recommend
    ):
        mock_extract.return_value = self.extraction

        mock_recommend.side_effect = RuntimeError(
            "Retrieval error"
        )

        with self.assertRaises(RuntimeError):
            retrieve_perfumes(self.query)

    @patch("app.pipeline.generate_response")
    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_complete_rag_pipeline(
        self, mock_extract,
        mock_recommend, mock_generate
    ):
        mock_extract.return_value = self.extraction
        mock_recommend.return_value = self.recommendations
        mock_generate.return_value = self.answer

        result = rag_pipeline(self.query)

        self.assertEqual(result["query"], self.query)
        self.assertEqual(result["criteria"], self.criteria)
        self.assertEqual(result["answer"], self.answer)

        self.assertEqual(
            result["invalid_criteria"],
            self.invalid_criteria
        )

        pd.testing.assert_frame_equal(
            result["recommendations"],
            self.recommendations
        )

        self.assertGreaterEqual(
            result["total_execution_time"],
            result["execution_time"]
        )

    @patch("app.pipeline.generate_response")
    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_generation_arguments(
        self, mock_extract,
        mock_recommend, mock_generate
    ):
        mock_extract.return_value = self.extraction
        mock_recommend.return_value = self.recommendations
        mock_generate.return_value = self.answer

        rag_pipeline(self.query)

        mock_generate.assert_called_once()

        arguments = mock_generate.call_args.kwargs

        self.assertEqual(arguments["query"], self.query)

        self.assertEqual(
            arguments["criteria"],
            self.criteria
        )

        pd.testing.assert_frame_equal(
            arguments["recommendations"],
            self.recommendations
        )

    @patch("app.pipeline.generate_response")
    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_pipeline_custom_parameters(
        self, mock_extract,
        mock_recommend, mock_generate
    ):
        mock_extract.return_value = self.extraction
        mock_recommend.return_value = self.recommendations
        mock_generate.return_value = self.answer

        rag_pipeline(
            self.query,
            top_k=3,
            semantic_weight=0.8
        )

        mock_recommend.assert_called_once_with(
            query=self.query,
            criteria=self.criteria,
            top_k=3,
            semantic_weight=0.8
        )

    @patch("app.pipeline.generate_response")
    @patch("app.pipeline.recommend_perfumes_hybrid")
    @patch("app.pipeline.extract_criteria")
    def test_generation_error(
        self, mock_extract,
        mock_recommend, mock_generate
    ):
        mock_extract.return_value = self.extraction
        mock_recommend.return_value = self.recommendations

        mock_generate.side_effect = ValueError(
            "Réponse vide"
        )

        with self.assertRaises(ValueError):
            rag_pipeline(self.query)


if __name__ == "__main__":
    unittest.main()

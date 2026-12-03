
import unittest

from pydantic import ValidationError

from app.schemas import RecommendationRequest
from app.config import (
    DEFAULT_TOP_K,
    DEFAULT_SEMANTIC_WEIGHT
)


class TestRecommendationRequest(unittest.TestCase):

    def test_valid_request(self):
        request = RecommendationRequest(
            query="Je cherche un parfum frais pour l'été",
            top_k=5,
            semantic_weight=0.4
        )

        self.assertEqual(request.top_k, 5)
        self.assertEqual(request.semantic_weight, 0.4)

    def test_default_values(self):
        request = RecommendationRequest(
            query="Je cherche un parfum floral"
        )

        self.assertEqual(request.top_k, DEFAULT_TOP_K)
        self.assertEqual(
            request.semantic_weight,
            DEFAULT_SEMANTIC_WEIGHT
        )

    def test_empty_query(self):
        with self.assertRaises(ValidationError):
            RecommendationRequest(query="")

    def test_query_too_short(self):
        with self.assertRaises(ValidationError):
            RecommendationRequest(query="ab")

    def test_query_too_long(self):
        with self.assertRaises(ValidationError):
            RecommendationRequest(query="a" * 2001)

    def test_invalid_top_k(self):
        for value in [0, -1, 21]:
            with self.subTest(top_k=value):
                with self.assertRaises(ValidationError):
                    RecommendationRequest(
                        query="Un parfum frais",
                        top_k=value
                    )

    def test_invalid_semantic_weight(self):
        for value in [-0.1, 1.1]:
            with self.subTest(semantic_weight=value):
                with self.assertRaises(ValidationError):
                    RecommendationRequest(
                        query="Un parfum frais",
                        semantic_weight=value
                    )

    def test_query_whitespace(self):
        request = RecommendationRequest(
            query="   Un parfum frais   "
        )

        self.assertEqual(request.query, "Un parfum frais")


if __name__ == "__main__":
    unittest.main()

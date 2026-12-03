
import unittest
import pandas as pd
import httpx
import ollama

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app, recommendation_lock

from app.config import (
    DEFAULT_TOP_K,
    DEFAULT_SEMANTIC_WEIGHT,
    MAX_RECOMMENDATIONS
)


class TestAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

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
            "characters": [],
            "seasons": [],
            "times_of_day": [],
            "required_notes": [],
            "excluded_notes": []
        }

        self.recommendations = pd.DataFrame([
            {
                "name": f"Perfume {i}",
                "description": "Un parfum frais.",
                "family": "Citrus",
                "character": ["fresh"],
                "seasons": ["summer"],
                "times_of_day": ["day"],
                "top_notes": ["lemon"],
                "heart_notes": ["rose"],
                "base_notes": ["musk"],
                "criteria_score": 1.0,
                "semantic_score": 0.8,
                "hybrid_score": 0.92
            }
            for i in range(1, MAX_RECOMMENDATIONS + 3)
        ])

        self.pipeline_result = {
            "query": self.query,
            "criteria": self.criteria,
            "invalid_criteria": self.invalid_criteria,
            "recommendations": self.recommendations,
            "answer": "Nous vous recommandons Perfume 1.",
            "execution_time": 0.5,
            "total_execution_time": 1.0
        }

    # ==============================
    # ENDPOINTS GENERAUX
    # ==============================

    def test_root_endpoint(self):

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json(),
            {
                "message": "Welcome to Givaudan AI API",
                "status": "running"
            }
        )

    def test_health_endpoint(self):

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["total_perfumes"], 1479)
        self.assertEqual(data["embedding_dimension"], 384)

    def test_openapi_endpoint(self):

        response = self.client.get("/openapi.json")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["info"]["title"],
            "Givaudan AI API"
        )

        self.assertIn("/recommend", data["paths"])
        self.assertIn("/health", data["paths"])

    # ==============================
    # RECOMMANDATIONS
    # ==============================

    @patch("app.main.rag_pipeline")
    def test_successful_recommendation(self, mock_pipeline):

        mock_pipeline.return_value = self.pipeline_result

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["query"], self.query)
        self.assertEqual(data["criteria"], self.criteria)

        self.assertEqual(
            data["invalid_criteria"],
            self.invalid_criteria
        )

        self.assertEqual(
            data["answer"],
            self.pipeline_result["answer"]
        )

        self.assertEqual(data["execution_time"], 0.5)
        self.assertEqual(data["total_execution_time"], 1.0)

    @patch("app.main.rag_pipeline")
    def test_default_parameters(self, mock_pipeline):

        mock_pipeline.return_value = self.pipeline_result

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 200)

        mock_pipeline.assert_called_once_with(
            query=self.query,
            top_k=DEFAULT_TOP_K,
            semantic_weight=DEFAULT_SEMANTIC_WEIGHT
        )

    @patch("app.main.rag_pipeline")
    def test_custom_parameters(self, mock_pipeline):

        mock_pipeline.return_value = self.pipeline_result

        response = self.client.post(
            "/recommend",
            json={
                "query": self.query,
                "top_k": 10,
                "semantic_weight": 0.7
            }
        )

        self.assertEqual(response.status_code, 200)

        mock_pipeline.assert_called_once_with(
            query=self.query,
            top_k=10,
            semantic_weight=0.7
        )

    @patch("app.main.rag_pipeline")
    def test_maximum_recommendations(self, mock_pipeline):

        mock_pipeline.return_value = self.pipeline_result

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 200)

        recommendations = response.json()["recommendations"]

        self.assertEqual(
            len(recommendations),
            MAX_RECOMMENDATIONS
        )

        self.assertEqual(
            [perfume["name"] for perfume in recommendations],
            self.recommendations.head(
                MAX_RECOMMENDATIONS
            )["name"].tolist()
        )

    @patch("app.main.rag_pipeline")
    def test_recommendation_schema(self, mock_pipeline):

        mock_pipeline.return_value = self.pipeline_result

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 200)

        expected_fields = {
            "name",
            "description",
            "family",
            "character",
            "seasons",
            "times_of_day",
            "top_notes",
            "heart_notes",
            "base_notes"
        }

        for perfume in response.json()["recommendations"]:

            self.assertEqual(
                set(perfume.keys()),
                expected_fields
            )

    @patch("app.main.rag_pipeline")
    def test_empty_recommendations(self, mock_pipeline):

        mock_pipeline.return_value = {
            **self.pipeline_result,
            "recommendations": pd.DataFrame(),
            "answer": "Aucun parfum trouvé."
        }

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["recommendations"],
            []
        )

    # ==============================
    # VALIDATION DES REQUETES
    # ==============================

    @patch("app.main.rag_pipeline")
    def test_missing_query(self, mock_pipeline):

        response = self.client.post(
            "/recommend",
            json={}
        )

        self.assertEqual(response.status_code, 422)
        mock_pipeline.assert_not_called()

    @patch("app.main.rag_pipeline")
    def test_empty_query(self, mock_pipeline):

        response = self.client.post(
            "/recommend",
            json={"query": ""}
        )

        self.assertEqual(response.status_code, 422)
        mock_pipeline.assert_not_called()

    @patch("app.main.rag_pipeline")
    def test_short_query(self, mock_pipeline):

        response = self.client.post(
            "/recommend",
            json={"query": "ab"}
        )

        self.assertEqual(response.status_code, 422)
        mock_pipeline.assert_not_called()

    @patch("app.main.rag_pipeline")
    def test_long_query(self, mock_pipeline):

        response = self.client.post(
            "/recommend",
            json={"query": "a" * 2001}
        )

        self.assertEqual(response.status_code, 422)
        mock_pipeline.assert_not_called()

    @patch("app.main.rag_pipeline")
    def test_invalid_top_k(self, mock_pipeline):

        for value in [0, -1, 21]:

            with self.subTest(top_k=value):

                response = self.client.post(
                    "/recommend",
                    json={
                        "query": self.query,
                        "top_k": value
                    }
                )

                self.assertEqual(response.status_code, 422)

        mock_pipeline.assert_not_called()

    @patch("app.main.rag_pipeline")
    def test_invalid_semantic_weight(self, mock_pipeline):

        for value in [-0.1, 1.1]:

            with self.subTest(semantic_weight=value):

                response = self.client.post(
                    "/recommend",
                    json={
                        "query": self.query,
                        "semantic_weight": value
                    }
                )

                self.assertEqual(response.status_code, 422)

        mock_pipeline.assert_not_called()

    # ==============================
    # GESTION DES ERREURS
    # ==============================

    @patch("app.main.rag_pipeline")
    def test_timeout_error(self, mock_pipeline):

        mock_pipeline.side_effect = httpx.ReadTimeout(
            "Ollama timeout"
        )

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 504)

    @patch("app.main.rag_pipeline")
    def test_httpx_connection_error(self, mock_pipeline):

        mock_pipeline.side_effect = httpx.ConnectError(
            "Connection failed"
        )

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 503)

    @patch("app.main.rag_pipeline")
    def test_connection_error(self, mock_pipeline):

        mock_pipeline.side_effect = ConnectionError(
            "Ollama unavailable"
        )

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 503)

    @patch("app.main.rag_pipeline")
    def test_ollama_response_error(self, mock_pipeline):

        mock_pipeline.side_effect = ollama.ResponseError(
            "Ollama error",
            status_code=500
        )

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 502)

    @patch("app.main.rag_pipeline")
    def test_value_error(self, mock_pipeline):

        mock_pipeline.side_effect = ValueError(
            "JSON invalide"
        )

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 502)

    @patch("app.main.rag_pipeline")
    def test_unexpected_error(self, mock_pipeline):

        mock_pipeline.side_effect = RuntimeError(
            "Unexpected error"
        )

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 500)

    # ==============================
    # PROTECTION CONTRE LA CONCURRENCE
    # ==============================

    @patch("app.main.rag_pipeline")
    def test_busy_engine(self, mock_pipeline):

        acquired = recommendation_lock.acquire(
            blocking=False
        )

        self.assertTrue(acquired)

        try:

            response = self.client.post(
                "/recommend",
                json={"query": self.query}
            )

            self.assertEqual(response.status_code, 503)

            self.assertIn(
                "occupé",
                response.json()["detail"]
            )

            mock_pipeline.assert_not_called()

        finally:

            recommendation_lock.release()

    @patch("app.main.rag_pipeline")
    def test_lock_released_after_success(self, mock_pipeline):

        mock_pipeline.return_value = self.pipeline_result

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 200)

        self.assertFalse(
            recommendation_lock.locked()
        )

    @patch("app.main.rag_pipeline")
    def test_lock_released_after_error(self, mock_pipeline):

        mock_pipeline.side_effect = ValueError(
            "Invalid response"
        )

        response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(response.status_code, 502)

        self.assertFalse(
            recommendation_lock.locked()
        )

    @patch("app.main.rag_pipeline")
    def test_recovery_after_error(self, mock_pipeline):

        mock_pipeline.side_effect = [
            httpx.ReadTimeout("Timeout"),
            self.pipeline_result
        ]

        first_response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        second_response = self.client.post(
            "/recommend",
            json={"query": self.query}
        )

        self.assertEqual(first_response.status_code, 504)
        self.assertEqual(second_response.status_code, 200)

        self.assertFalse(
            recommendation_lock.locked()
        )

    # ==============================
    # CONFIGURATION CORS
    # ==============================

    def test_cors_preflight(self):

        response = self.client.options(
            "/recommend",
            headers={
                "Origin": "https://frontend.example.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type"
            }
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.headers.get(
                "access-control-allow-origin"
            ),
            "*"
        )

        self.assertIn(
            "POST",
            response.headers.get(
                "access-control-allow-methods",
                ""
            )
        )


if __name__ == "__main__":
    unittest.main()

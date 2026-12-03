
import unittest
import json
import pandas as pd

from unittest.mock import patch, MagicMock

from app.generation import (
    build_context,
    generate_response
)

from app.prompts import generation_prompt

from app.config import (
    LLM_MODEL,
    GENERATION_TEMPERATURE,
    GENERATION_MAX_TOKENS,
    MAX_RECOMMENDATIONS
)


class TestGeneration(unittest.TestCase):

    def setUp(self):
        self.query = "Un parfum frais pour l'été"

        self.criteria = {
            "characters": ["fresh"],
            "seasons": ["summer"],
            "times_of_day": [],
            "required_notes": [],
            "excluded_notes": []
        }

        self.recommendations = pd.DataFrame([
            {
                "name": f"Perfume {i}",
                "description": "Un parfum frais et léger.",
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

        self.answer = (
            "Nous vous recommandons Perfume 1."
        )

    def mock_response(self, content, done_reason="stop"):
        response = MagicMock()
        response.done_reason = done_reason
        response.message.content = content

        return response

    def test_context_is_valid_json(self):
        context = build_context(self.recommendations)

        parsed_context = json.loads(context)

        self.assertIsInstance(parsed_context, list)

        self.assertEqual(
            len(parsed_context),
            len(self.recommendations)
        )

    def test_context_required_fields(self):
        context = json.loads(
            build_context(self.recommendations)
        )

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

        for perfume in context:
            self.assertEqual(
                set(perfume.keys()),
                expected_fields
            )

    def test_context_excludes_scores(self):
        context = json.loads(
            build_context(self.recommendations)
        )

        for perfume in context:
            self.assertNotIn("criteria_score", perfume)
            self.assertNotIn("semantic_score", perfume)
            self.assertNotIn("hybrid_score", perfume)

    def test_context_preserves_values(self):
        context = json.loads(
            build_context(self.recommendations)
        )

        self.assertEqual(
            context[0]["name"],
            "Perfume 1"
        )

        self.assertEqual(
            context[0]["top_notes"],
            ["lemon"]
        )

        self.assertEqual(
            context[0]["description"],
            "Un parfum frais et léger."
        )

    def test_context_preserves_unicode(self):
        context = build_context(self.recommendations)

        self.assertIn("léger", context)

    @patch("app.generation.client.chat")
    def test_empty_recommendations(self, mock_chat):
        answer = generate_response(
            self.query,
            self.criteria,
            pd.DataFrame()
        )

        self.assertEqual(
            answer,
            "Aucun parfum correspondant à vos critères "
            "n'a été trouvé dans notre base."
        )

        mock_chat.assert_not_called()

    @patch("app.generation.client.chat")
    def test_successful_generation(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            self.answer
        )

        answer = generate_response(
            self.query,
            self.criteria,
            self.recommendations
        )

        self.assertEqual(answer, self.answer)
        mock_chat.assert_called_once()

    @patch("app.generation.client.chat")
    def test_maximum_recommendations(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            self.answer
        )

        generate_response(
            self.query,
            self.criteria,
            self.recommendations
        )

        user_prompt = (
            mock_chat.call_args.kwargs["messages"][1]
            ["content"]
        )

        context_json = user_prompt.split(
            "Parfums disponibles :", 1
        )[1].strip()

        context = json.loads(context_json)

        self.assertEqual(
            len(context),
            MAX_RECOMMENDATIONS
        )

        self.assertEqual(
            [perfume["name"] for perfume in context],
            self.recommendations.head(
                MAX_RECOMMENDATIONS
            )["name"].tolist()
        )

    @patch("app.generation.client.chat")
    def test_prompt_contains_query_and_criteria(
        self, mock_chat
    ):
        mock_chat.return_value = self.mock_response(
            self.answer
        )

        generate_response(
            self.query,
            self.criteria,
            self.recommendations
        )

        messages = mock_chat.call_args.kwargs["messages"]

        self.assertEqual(
            messages[0]["content"],
            generation_prompt
        )

        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")

        self.assertIn(
            self.query,
            messages[1]["content"]
        )

        self.assertIn(
            json.dumps(self.criteria, ensure_ascii=False),
            messages[1]["content"]
        )

    @patch("app.generation.client.chat")
    def test_truncated_response(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            "Réponse incomplète",
            done_reason="length"
        )

        with self.assertRaisesRegex(
            ValueError, "limite maximale"
        ):
            generate_response(
                self.query,
                self.criteria,
                self.recommendations
            )

    @patch("app.generation.client.chat")
    def test_empty_response(self, mock_chat):
        mock_chat.return_value = self.mock_response("")

        with self.assertRaisesRegex(
            ValueError, "réponse vide"
        ):
            generate_response(
                self.query,
                self.criteria,
                self.recommendations
            )

    @patch("app.generation.client.chat")
    def test_whitespace_response(self, mock_chat):
        mock_chat.return_value = self.mock_response("   ")

        with self.assertRaisesRegex(
            ValueError, "réponse vide"
        ):
            generate_response(
                self.query,
                self.criteria,
                self.recommendations
            )

    @patch("app.generation.client.chat")
    def test_ollama_configuration(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            self.answer
        )

        generate_response(
            self.query,
            self.criteria,
            self.recommendations
        )

        arguments = mock_chat.call_args.kwargs

        self.assertEqual(
            arguments["model"],
            LLM_MODEL
        )

        self.assertEqual(
            arguments["options"]["temperature"],
            GENERATION_TEMPERATURE
        )

        self.assertEqual(
            arguments["options"]["num_predict"],
            GENERATION_MAX_TOKENS
        )


if __name__ == "__main__":
    unittest.main()


import unittest
import json

from unittest.mock import patch, MagicMock

from app.extraction import (
    validate_criteria,
    extract_criteria,
    criteria_vocabulary
)

from app.config import (
    LLM_MODEL,
    EXTRACTION_TEMPERATURE,
    EXTRACTION_MAX_TOKENS
)


def empty_criteria():
    return {
        "characters": [],
        "seasons": [],
        "times_of_day": [],
        "required_notes": [],
        "excluded_notes": []
    }


class TestValidateCriteria(unittest.TestCase):

    def test_valid_criteria(self):
        criteria = {
            key: [values[0]]
            for key, values in criteria_vocabulary.items()
        }

        valid, invalid = validate_criteria(criteria)

        self.assertEqual(valid, criteria)
        self.assertEqual(invalid, empty_criteria())

    def test_empty_criteria(self):
        valid, invalid = validate_criteria(empty_criteria())

        self.assertEqual(valid, empty_criteria())
        self.assertEqual(invalid, empty_criteria())

    def test_missing_attributes(self):
        valid, invalid = validate_criteria({})

        self.assertEqual(valid, empty_criteria())
        self.assertEqual(invalid, empty_criteria())

    def test_unknown_criteria(self):
        criteria = empty_criteria()
        criteria["characters"] = ["unknown_character_xyz"]

        valid, invalid = validate_criteria(criteria)

        self.assertEqual(valid["characters"], [])
        self.assertEqual(
            invalid["characters"],
            ["unknown_character_xyz"]
        )

    def test_mixed_criteria(self):
        character = criteria_vocabulary["characters"][0]

        criteria = empty_criteria()
        criteria["characters"] = [
            character,
            "unknown_character_xyz"
        ]

        valid, invalid = validate_criteria(criteria)

        self.assertEqual(valid["characters"], [character])
        self.assertEqual(
            invalid["characters"],
            ["unknown_character_xyz"]
        )

    def test_normalization(self):
        character = criteria_vocabulary["characters"][0]

        criteria = empty_criteria()
        criteria["characters"] = [
            f"  {character.upper()}  "
        ]

        valid, invalid = validate_criteria(criteria)

        self.assertEqual(valid["characters"], [character])
        self.assertEqual(invalid["characters"], [])

    def test_duplicate_removal(self):
        character = criteria_vocabulary["characters"][0]

        criteria = empty_criteria()
        criteria["characters"] = [
            character,
            character,
            character.upper()
        ]

        valid, _ = validate_criteria(criteria)

        self.assertEqual(valid["characters"], [character])

    def test_invalid_dictionary(self):
        with self.assertRaises(ValueError):
            validate_criteria(["invalid"])

    def test_invalid_attribute_type(self):
        criteria = empty_criteria()
        criteria["characters"] = "fresh"

        with self.assertRaises(ValueError):
            validate_criteria(criteria)

    def test_invalid_list_content(self):
        criteria = empty_criteria()
        criteria["characters"] = [123]

        with self.assertRaises(ValueError):
            validate_criteria(criteria)


class TestExtractCriteria(unittest.TestCase):

    def mock_response(self, content, done_reason="stop"):
        response = MagicMock()
        response.done_reason = done_reason
        response.message.content = content

        return response

    @patch("app.extraction.client.chat")
    def test_successful_extraction(self, mock_chat):
        criteria = empty_criteria()
        criteria["characters"] = [
            criteria_vocabulary["characters"][0]
        ]

        mock_chat.return_value = self.mock_response(
            json.dumps(criteria)
        )

        result = extract_criteria("Un parfum frais")

        self.assertEqual(result["raw_criteria"], criteria)
        self.assertEqual(result["valid_criteria"], criteria)
        self.assertEqual(
            result["invalid_criteria"],
            empty_criteria()
        )
        self.assertGreaterEqual(result["execution_time"], 0)

        mock_chat.assert_called_once()

    @patch("app.extraction.client.chat")
    def test_invalid_json(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            "Invalid JSON"
        )

        with self.assertRaisesRegex(ValueError, "JSON invalide"):
            extract_criteria("Un parfum frais")

    @patch("app.extraction.client.chat")
    def test_truncated_response(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            "{}",
            done_reason="length"
        )

        with self.assertRaisesRegex(ValueError, "limite maximale"):
            extract_criteria("Un parfum frais")

    @patch("app.extraction.client.chat")
    def test_invalid_response_type(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            json.dumps(["invalid"])
        )

        with self.assertRaisesRegex(ValueError, "dictionnaire"):
            extract_criteria("Un parfum frais")

    @patch("app.extraction.client.chat")
    def test_missing_response_keys(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            json.dumps({"characters": []})
        )

        with self.assertRaisesRegex(ValueError, "Structure"):
            extract_criteria("Un parfum frais")

    @patch("app.extraction.client.chat")
    def test_unexpected_response_keys(self, mock_chat):
        criteria = empty_criteria()
        criteria["unknown_key"] = []

        mock_chat.return_value = self.mock_response(
            json.dumps(criteria)
        )

        with self.assertRaisesRegex(ValueError, "Structure"):
            extract_criteria("Un parfum frais")

    @patch("app.extraction.client.chat")
    def test_ollama_configuration(self, mock_chat):
        mock_chat.return_value = self.mock_response(
            json.dumps(empty_criteria())
        )

        extract_criteria("Un parfum frais")

        arguments = mock_chat.call_args.kwargs

        self.assertEqual(arguments["model"], LLM_MODEL)
        self.assertEqual(arguments["format"], "json")

        self.assertEqual(
            arguments["options"]["temperature"],
            EXTRACTION_TEMPERATURE
        )

        self.assertEqual(
            arguments["options"]["num_predict"],
            EXTRACTION_MAX_TOKENS
        )

        self.assertEqual(
            arguments["messages"][1]["content"],
            "Un parfum frais"
        )


if __name__ == "__main__":
    unittest.main()

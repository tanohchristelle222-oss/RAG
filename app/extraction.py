import json
import ollama

from time import perf_counter

from app.config import (
    LLM_MODEL,
    OLLAMA_HOST,
    EXTRACTION_TEMPERATURE,
    EXTRACTION_MAX_TOKENS,
    EXTRACTION_TIMEOUT
)

from app.prompts import (
    system_prompt_v3,
    allowed_values
)


# Vocabulaire autorisé pour chaque critère
criteria_vocabulary = {
    "characters": allowed_values["characters"],
    "seasons": allowed_values["seasons"],
    "times_of_day": allowed_values["times_of_day"],
    "required_notes": allowed_values["notes"],
    "excluded_notes": allowed_values["notes"]
}

# Configuration du client Ollama
client = ollama.Client(
    host=OLLAMA_HOST,
    timeout=EXTRACTION_TIMEOUT
)

def validate_criteria(criteria):

    validated_criteria = {}
    invalid_criteria = {}

    if not isinstance(criteria, dict):
        raise ValueError(
            "La réponse doit être un dictionnaire."
        )

    for attribute, vocabulary in criteria_vocabulary.items():

        values = criteria.get(attribute, [])

        if not isinstance(values, list) or not all(
            isinstance(value, str) for value in values
        ):
            raise ValueError(f"Format invalide : {attribute}")

        # Normalisation et suppression des doublons
        values = list(dict.fromkeys(
            value.strip().lower() for value in values
        ))

        # Valeurs autorisées
        validated_criteria[attribute] = [
            value for value in values
            if value in vocabulary
        ]

        # Valeurs inconnues
        invalid_criteria[attribute] = [
            value for value in values
            if value not in vocabulary
        ]

    return validated_criteria, invalid_criteria


def extract_criteria(query, prompt=system_prompt_v3):

    start = perf_counter()

    response = client.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": query
            }
        ],
        format="json",
        options={
            "temperature": EXTRACTION_TEMPERATURE,
            "num_predict": EXTRACTION_MAX_TOKENS
        }
    )

    # Vérifier si la limite de génération a été atteinte
    if response.done_reason == "length":
        raise ValueError(
            "L'extraction a atteint la limite maximale de tokens."
        )

    # Vérifier que la réponse est un JSON valide
    try:
        raw_criteria = json.loads(response.message.content)

    except json.JSONDecodeError as error:
        raise ValueError(
            "Le modèle a généré un JSON invalide."
        ) from error

    if not isinstance(raw_criteria, dict):
        raise ValueError(
            "La réponse doit être un dictionnaire."
        )

    if set(raw_criteria) != set(criteria_vocabulary):
        raise ValueError(
            "Structure des critères invalide."
        )

    valid, invalid = validate_criteria(raw_criteria)

    return {
        "raw_criteria": raw_criteria,
        "valid_criteria": valid,
        "invalid_criteria": invalid,
        "execution_time": perf_counter() - start
    }
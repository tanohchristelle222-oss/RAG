import ollama

from src.schemas import CustomerPreferences


MODEL_NAME = "qwen2.5:3b"

VALID_CHARACTERS = [
    "floral", "warm", "citrusy", "fresh",
    "sweet", "spicy", "woody", "fruity",
    "earthy", "creamy", "herbal", "powdery",
    "resinous", "musky", "green", "amber",
    "smoky", "clean", "salty", "leathery",
    "rich"
]

VALID_SEASONS = [
    "spring", "summer", "autumn", "winter"
]


INTENT_SYSTEM_PROMPT = f"""
Tu es l'assistant intelligent de Givaudan.

Ta mission est de comprendre les besoins
olfactifs d'un client à partir de sa conversation.

Extrais les préférences du client en respectant
la structure JSON demandée.

Caractères olfactifs autorisés :
{", ".join(VALID_CHARACTERS)}

Saisons autorisées :
{", ".join(VALID_SEASONS)}

Règles :

- Analyse l'ensemble de la conversation.
- Conserve les préférences précédentes,
  sauf si le client les modifie.
- Utilise les valeurs anglaises autorisées.
- N'invente aucune préférence.
- Les informations inconnues restent nulles
  ou vides.
- Distingue les préférences positives
  des exclusions strictes.
- Une préférence pour un parfum peu sucré
  ne signifie pas une exclusion totale du sucré.
- Ne propose aucun nom de fragrance.
- Construis semantic_query en langage naturel,
  en conservant les nuances du besoin client.
- Si le besoin olfactif est trop vague,
  pose une seule question de clarification.
- Si le besoin est suffisamment précis,
  clarification_question doit être null.
- Pose les questions en français.
"""


def extract_preferences(
    messages: list[dict]
) -> CustomerPreferences:

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": INTENT_SYSTEM_PROMPT
            },
            *messages
        ],
        format=CustomerPreferences.model_json_schema(),
        options={"temperature": 0}
    )

    preferences = CustomerPreferences.model_validate_json(
        response.message.content
    )

    preferences.desired_characters = [
        value
        for value in preferences.desired_characters
        if value in VALID_CHARACTERS
    ]

    preferences.excluded_characters = [
        value
        for value in preferences.excluded_characters
        if value in VALID_CHARACTERS
    ]

    preferences.desired_seasons = [
        value
        for value in preferences.desired_seasons
        if value in VALID_SEASONS
    ]

    return preferences
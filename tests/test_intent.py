from src.intent import extract_preferences


messages = [
    {
        "role": "user",
        "content": (
            "Je veux lancer une brume parfumante "
            "pour les jeunes femmes. Je recherche "
            "une fragrance fruitée et fraîche "
            "qui rappelle les vacances d'été. "
            "Je ne veux aucune note sucrée."
        )
    }
]

preferences = extract_preferences(messages)

print(preferences.model_dump_json(indent=4))
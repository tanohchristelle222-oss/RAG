# Givaudan AI Challenge — backend MVP

Depuis la racine, dans le venv existant :

```powershell
pip install -r requirements.txt
python -m tests.test_intent
python -m unittest discover -s tests -p test_backend.py
uvicorn src.main:app --reload
```

Ollama doit être actif localement, avec qwen2.5:3b. Pour essayer 7B si installé : `$env:OLLAMA_MODEL = "qwen2.5:7b"` avant de lancer Uvicorn. Le modèle d'embeddings MiniLM du notebook 03 doit déjà être dans le cache local. Aucun téléchargement automatique du modèle d'embeddings.

Swagger : http://127.0.0.1:8000/docs — POST /api/chat

```json
{"session_id":"demo-001","message":"Je veux lancer une brume fruitée et fraîche pour l'été, sans aucune note sucrée."}
```

Réutiliser le session_id pour poursuivre la conversation, en choisir un nouveau pour recommencer. Historique en mémoire, limité à 20 messages, perdu au redémarrage. API locale de démonstration, sans authentification ni CORS : ne pas exposer publiquement telle quelle.

Le moteur conserve alpha=0.4 du notebook 04 et normalise le cosinus par (cos+1)/2. Les exclusions sont appliquées aux tags, pas à une mesure de sucrosité. Le catalogue est un proxy public de parfums commerciaux, pas un catalogue Givaudan ; compatibilité technique et disponibilité non vérifiées. Le score n'est pas une probabilité.

Site Givaudan Atelier (designGivaudan) : `POST /atelier/chat` suit le contrat du site (un tour à la fois, transcript dans `projectState.history`). Le client décrit d'abord son projet librement, puis l'assistant pose une à une les questions manquantes (produit, ambiance, cible, intensité), chacune une seule fois, et recommande 3 fragrances. Le LLM ne choisit jamais les fragrances. CORS ouvert à localhost:5500 et 3000 (`ALLOWED_ORIGINS`).

Ancrage du brief : un champ extrait par le LLM n'est gardé que si les mots du client le justifient (le 3B recopie l'exemple du prompt ou sur-interprète « élégante »). « sans sucré » est une exclusion stricte ; « pas trop sucré » est une nuance (`softened_characters`), pénalisée de 0,1 dans le score sans être filtrée. Une fragrance dont le nom vise l'autre genre que la cible (« pour Homme » pour « Femmes ») est pénalisée de 0,15. Ces deux pénalités sont des hypothèses à calibrer.

Seuil de pertinence : chaque recommandation porte `criteria_coverage`, la part des critères explicites (caractères + saisons) qu'elle respecte, et `partial_match` si cette part est inférieure à 0,7 (hypothèse du brief, à calibrer). Si aucune recommandation n'atteint le seuil, la réponse passe `partial_match` et `expert_contact_suggested` à true, et le message propose un expert Givaudan. Le seuil ne porte pas sur le score total, trop tassé (~0,7–0,9) pour départager, même pour une requête absurde. Sans critère explicite (univers émotionnel seul), la couverture vaut null et aucun seuil n'est appliqué.

Tests automatisés : catalogue réel, alignement, filtre, classement avec vecteur de test et endpoints avec LLM simulé. Le test d'intention et l'inférence réelle doivent être exécutés sur la machine équipée d'Ollama et du modèle MiniLM. Le prompt et le schéma ont été modifiés mais leur qualité réelle reste à vérifier.

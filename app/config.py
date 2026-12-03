from pathlib import Path

# Chemin racine du projet
BASE_DIR = Path(__file__).resolve().parent.parent

# Répertoire des données
DATA_DIR = BASE_DIR / "data"

# Fichiers de données
FRAGRANCES_PATH = DATA_DIR / "fragrances_vectorized.json"
EMBEDDINGS_PATH = DATA_DIR / "perfume_embeddings.npy"

# Modèles
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "qwen2.5:3b"

# Configuration Ollama
OLLAMA_HOST = "http://localhost:11434"

# Paramètres de recherche
DEFAULT_TOP_K = 5
DEFAULT_SEMANTIC_WEIGHT = 0.4

# Paramètres d'extraction
EXTRACTION_TEMPERATURE = 0
EXTRACTION_MAX_TOKENS = 256
EXTRACTION_TIMEOUT = 120.0

# Paramètres de génération
GENERATION_TEMPERATURE = 0.3
GENERATION_MAX_TOKENS = 512
GENERATION_TIMEOUT = 180.0

# Nombre de parfums présentés au client
MAX_RECOMMENDATIONS = 3
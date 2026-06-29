"""Configuration centrale du système Agentic RAG."""
import os

# --- Chemins ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
KB_PATH = os.path.join(DATA_DIR, "knowledge_base.json")
VECTORSTORE_DIR = os.path.join(DATA_DIR, "chroma_db")

# --- Modèles ---
# Modèle d'embedding (local, gratuit, multilingue)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# LLM : fournisseur et modèle configurables via les variables d'environnement
# LLM_PROVIDER (anthropic | openai | ollama) et LLM_MODEL.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
LLM_TEMPERATURE = 0.0

# --- Paramètres RAG ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 3                 # nombre de documents récupérés par recherche
RELEVANCE_THRESHOLD = 0.10  # seuil de pertinence (scores Chroma souvent bas/négatifs)
MAX_AGENT_STEPS = 6        # garde-fou contre les boucles infinies

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
EVAL_DATA_PATH = DATA_DIR / "eval_questions.json"
INDEX_DIR = PROJECT_ROOT / "storage" / "faiss_index"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "google/flan-t5-small"

# Semantic chunking parameters
SEMANTIC_BREAKPOINT_PERCENTILE = 35
MIN_CHUNK_CHARS = 120
MAX_CHUNK_CHARS = 380

# Retrieval parameters
DEFAULT_TOP_K = 4
MIN_SIMILARITY_SCORE = 0.20
MAX_HISTORY_TURNS = 5

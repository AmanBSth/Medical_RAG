
# API Configuration
API_KEY = "your api key"
MODEL = "openai/gpt-4o-mini"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Qdrant Configuration
COLLECTION = "medical_rag_chunks"
PAPER_INFO_COLLECTION = "medical_papers_info"
VECTOR_SIZE = 384
DEFAULT_STORAGE_PATH = "./qdrant_storage"

# Text Processing Configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Grobid Configuration
GROBID_BASE_URL = "https://kermitt2-grobid.hf.space"
GROBID_TIMEOUT = 120

# Search Configuration
DEFAULT_TOP_K = 5
"""Central configuration (reads .env)."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

DATASET_NAME = "CShorten/ML-ArXiv-Papers"
DATASET_SIZE = int(os.getenv("DATASET_SIZE", 2000))
EMBED_MODEL = "all-MiniLM-L6-v2"
SUMMARY_MODEL = "facebook/bart-large-cnn"
NER_MODEL = os.getenv("NER_MODEL", "dslim/bert-large-NER")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
CHUNK_SIZE = 800      # characters
CHUNK_OVERLAP = 150
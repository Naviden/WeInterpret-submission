"""Repository paths."""
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CACHE_PATH = os.path.join(PROJECT_ROOT, "data", "cache") + os.sep             # WordNet path cache, fit encodings
INTERIM_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "interim") + os.sep     # word-embedding cache of the mapping pipeline

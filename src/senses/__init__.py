"""WordNet paths and sense selection."""
from src.senses.strategies import STRATEGIES, MostFrequentSense, load
from src.senses import wordnet_paths

__all__ = ["MostFrequentSense", "STRATEGIES", "load", "wordnet_paths"]

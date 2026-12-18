import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT/'data'
MOVIES_PATH = PROJECT_ROOT/'data'/'movies.json'
STOPWORDS_PATH = PROJECT_ROOT/'data'/'stopwords.txt'
GOLDEN_DATASET_PATH = PROJECT_ROOT/'data'/'golden_dataset.json'
CACHE_PATH = PROJECT_ROOT/'cache'

def load_movies()-> list[dict]:
    with open(MOVIES_PATH,'r') as f:
        data = json.load(f)

    return data["movies"]

def load_stopwords():
    with open(STOPWORDS_PATH, 'r') as f:
        return f.read().splitlines()

def normalize_scores(scores: list[float]) -> list[float]:
    """Min-max normalize scores into the range 0 to 1."""
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)
    if min_score == max_score:
        return [1.0] * len(scores)

    return [(score - min_score) / (max_score - min_score) for score in scores]

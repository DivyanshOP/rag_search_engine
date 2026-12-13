import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT/'data'
MOVIES_PATH = PROJECT_ROOT/'data'/'movies.json'
STOPWORDS_PATH = PROJECT_ROOT/'data'/'stopwords.txt'
CACHE_PATH = PROJECT_ROOT/'cache'

def load_movies()-> list[dict]:
    with open(MOVIES_PATH,'r') as f:
        data = json.load(f)

    return data["movies"]

def load_stopwords():
    with open(STOPWORDS_PATH, 'r') as f:
        return f.read().splitlines()
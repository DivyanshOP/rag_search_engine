import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH_1 = PROJECT_ROOT/'data'/'movies.json'
DATA_PATH_2 = PROJECT_ROOT/'data'/'stopwords.txt'


def load_movies()-> list[dict]:
    with open(DATA_PATH_1,'r') as f:
        data = json.load(f)

    return data["movies"]

def load_stopwords():
    with open(DATA_PATH_2, 'r') as f:
        return f.read().splitlines()
from tomllib import load

from sentence_transformers import SentenceTransformer
import numpy as np
from lib.search_utils import (
    CACHE_PATH,
    load_movies
)
from pathlib import Path

class SemanticSearch:
    def __init__(self):
        self.model_name = "all-MiniLM-L6-v2"
        self.model = SentenceTransformer(self.model_name)
        self.emdeddings = None
        self.documents = None
        self.document_map = {}
        self.embeddings_path = Path(f"{CACHE_PATH}/movie_embeddings")
    def generate_emdeddings(self,text):
        if not text or not text.strip():
            raise ValueError("Wth bro, where is the text")
        return self.model.encode([text])[0]
    def build_embeddings(self,documents):
        self.documents= documents
        self.document_map = {}
        movie_strings = []
        for document in documents:
            self.document_map[document['id']] = document
            movie_strings.append(f"{document['title']}: {document['description']}")

        self.emdeddings = self.model.encode(movie_strings,show_progress_bar= True)
        np.save(self.embeddings_path,self.emdeddings)
        return self.emdeddings
    def load_or_create_embeddings(self, documents):
        self.documents= documents
        self.document_map = {}
        for document in documents:
            self.document_map[document['id']] = document
        if self.embeddings_path.exists():
            with open(self.embeddings_path,'rb') as f:
                self.emdeddings = np.load(f)
            if len(self.emdeddings) == len(documents):
                return self.emdeddings

        return self.build_embeddings(documents)
    def search(self, query, limit):
        query_vec = self.generate_emdeddings(query)
        # if self.emdeddings==None:
        #     raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")

        movies_score = []
        for emb,doc in zip(self.emdeddings,self.documents):
            score = cosine_similarity(query_vec,emb)
            movies_score.append((score,doc))
        movies_score_srted = sorted(movies_score,reverse=True,key = lambda x: x[0])
        movies_score_srted=movies_score_srted[:limit]
        res = []
        for score,doc in movies_score_srted:
            res.append({
                "score" : score,
                "title":doc['title'],
                "description" : doc['description'][:100]
            })
        return res

# model = SentenceTransformer("all-MiniLM-L6-v2")
def verify_embeddings():
    documents = load_movies()
    ss = SemanticSearch()
    embeddings  = ss.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )
def embed_text(text):
    ss = SemanticSearch()
    embedding = ss.generate_emdeddings(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")
def embed_query_text(query):
    ss = SemanticSearch()
    embedding = ss.generate_emdeddings(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")
def verify_model():
    sem_search = SemanticSearch()
    model = sem_search.model
    print(f"Model loaded: {model}")
    print(f"Max sequence length: {model.max_seq_length}")

def semantic_search(query, limit):
    ss = SemanticSearch()
    movies = load_movies()
    emb = ss.load_or_create_embeddings(movies)
    return ss.search(query,limit)

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

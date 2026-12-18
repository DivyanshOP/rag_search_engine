import json
import re
from tomllib import load

from sentence_transformers import SentenceTransformer
import numpy as np
from lib.search_utils import (
    CACHE_PATH,
    load_movies
)

class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        self.emdeddings = None
        self.documents = None
        self.document_map = {}
        self.embeddings_path = CACHE_PATH / "movie_embeddings.npy"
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

class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None
        self.chunk_embeddings_path = CACHE_PATH / "chunk_embeddings.npy"
        self.chunk_metadata_path = CACHE_PATH / "chunk_metadata.json"

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {document['id']: document for document in documents}

        all_chunks = []
        chunk_metadata = []
        for movie_idx, document in enumerate(documents):
            description = document['description']
            if not description or not description.strip():
                continue
            chunks = semantic_chunk_text(description, max_chunk_size=4, overlap=1)
            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append({
                    "movie_idx": movie_idx,
                    "chunk_idx": chunk_idx,
                    "total_chunks": len(chunks),
                })

        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata

        CACHE_PATH.mkdir(parents=True, exist_ok=True)
        np.save(self.chunk_embeddings_path, self.chunk_embeddings)
        with open(self.chunk_metadata_path, 'w') as f:
            json.dump({"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2)
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {document['id']: document for document in documents}

        if self.chunk_embeddings_path.exists() and self.chunk_metadata_path.exists():
            self.chunk_embeddings = np.load(self.chunk_embeddings_path)
            with open(self.chunk_metadata_path, 'r') as f:
                self.chunk_metadata = json.load(f)["chunks"]
            return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None or self.chunk_metadata is None:
            raise ValueError("No chunk embeddings loaded. Call `load_or_create_chunk_embeddings` first.")

        query_embedding = self.generate_emdeddings(query)

        chunk_scores = []
        for chunk_embedding, metadata in zip(self.chunk_embeddings, self.chunk_metadata):
            chunk_scores.append({
                "chunk_idx": metadata["chunk_idx"],
                "movie_idx": metadata["movie_idx"],
                "score": float(cosine_similarity(query_embedding, chunk_embedding)),
            })

        # A movie's score is the score of its best chunk
        movie_scores = {}
        for chunk_score in chunk_scores:
            movie_idx = chunk_score["movie_idx"]
            if movie_idx not in movie_scores or chunk_score["score"] > movie_scores[movie_idx]:
                movie_scores[movie_idx] = chunk_score["score"]

        top_movies = sorted(movie_scores.items(), key=lambda item: item[1], reverse=True)[:limit]

        results = []
        for movie_idx, score in top_movies:
            doc = self.documents[movie_idx]
            results.append({
                "id": doc["id"],
                "title": doc["title"],
                "document": doc["description"][:100],
                "score": round(score, 3),
            })
        return results

# model = SentenceTransformer("all-MiniLM-L6-v2")
def chunk_text(query:str,chunk_size:int,overlap:int):
    words = query.split()
    chunks = []
    step_size = chunk_size - overlap
    for i in range(0, len(words), step_size):
        chunks.append(" ".join(words[i:i + chunk_size]))
        # Stop at the last word, so no chunk is made of overlap alone
        if i + chunk_size >= len(words):
            break
    return {
        'chunks':chunks,
        'char_count':len(query)
    }
def semantic_chunk_text(text: str, max_chunk_size: int = 4, overlap: int = 0) -> list[str]:
    if max_chunk_size < 1:
        raise ValueError("max_chunk_size must be at least 1")
    if not 0 <= overlap < max_chunk_size:
        raise ValueError("overlap must be at least 0 and less than max_chunk_size")

    text = text.strip()
    if not text:
        return []
    # Text with no sentence-ending punctuation has no split points, so it stays one sentence
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text)]
    sentences = [sentence for sentence in sentences if sentence]

    chunks = []
    step_size = max_chunk_size - overlap
    for i in range(0, len(sentences), step_size):
        chunks.append(" ".join(sentences[i:i + max_chunk_size]))
        # Stop at the last sentence, so no chunk is made of overlap alone
        if i + max_chunk_size >= len(sentences):
            break
    return chunks
def verify_embeddings():
    documents = load_movies()
    ss = SemanticSearch()
    embeddings  = ss.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )
def embed_chunks():
    documents = load_movies()
    css = ChunkedSemanticSearch()
    embeddings = css.load_or_create_chunk_embeddings(documents)
    print(f"Generated {len(embeddings)} chunked embeddings")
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

def search_chunked(query: str, limit: int = 5) -> list[dict]:
    documents = load_movies()
    css = ChunkedSemanticSearch()
    css.load_or_create_chunk_embeddings(documents)
    return css.search_chunks(query, limit)

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

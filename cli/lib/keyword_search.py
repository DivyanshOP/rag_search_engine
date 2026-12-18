from lib.search_utils import (
    load_movies,
    load_stopwords,
    CACHE_PATH
)
import math
import os
from nltk.stem import PorterStemmer
from collections import (
    defaultdict,
    Counter
)
import pickle
import string
from constants import BM25_K1,BM25_B
class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(set)
        self.docmap = {}
        self.term_frequencies = defaultdict(Counter)
        self.index_path = CACHE_PATH/'index.pkl'
        self.docmap_path = CACHE_PATH/'docmap.pkl'
        self.term_frequencies_path = CACHE_PATH/'term_frequencies.pkl'
        self.doc_lengths_path = CACHE_PATH/'doc_lengths.pkl'
        self.doc_lengths = {}

    def __add_document(self, doc_id,text):
        tokens = tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        
        self.term_frequencies[doc_id].update(tokens)
        self.doc_lengths[doc_id]= len(tokens)
    def __get_avg_doc_length(self):
        sumi = 0
        num = 0
        for value in self.doc_lengths.values():
            sumi += value
            num += 1
        return 0 if num==0 else sumi/num

    def get_documents(self,term):
        return sorted(list(self.index[term]))
    def build(self):
        movies = load_movies()
        for movie in movies:
            doc_id = movie['id']
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(doc_id,text)
            self.docmap[doc_id] = movie
    def save(self):
        os.makedirs(CACHE_PATH,exist_ok=True)
        with open(self.index_path,'wb') as f:
            pickle.dump(self.index,f)

        with open(self.docmap_path,'wb') as f:
            pickle.dump(self.docmap,f)

        with open(self.term_frequencies_path,'wb') as f:
            pickle.dump(self.term_frequencies,f)

        with open(self.doc_lengths_path,'wb') as f:
            pickle.dump(self.doc_lengths,f)
    def load(self):
        try:
            with open(self.index_path,'rb') as f:
                self.index = pickle.load(f)
            with open(self.docmap_path,'rb') as f:
                self.docmap = pickle.load(f)
            with open(self.term_frequencies_path,'rb') as f:
                self.term_frequencies = pickle.load(f)
            with open(self.doc_lengths_path,'rb') as f:
                self.doc_lengths = pickle.load(f)
        except (FileNotFoundError, pickle.UnpicklingError):
            raise FileNotFoundError("File not found!")
    def get_tf(self,doc_id,term):
        token = tokenize_text(term)
        if len(token) != 1:
            raise ValueError("Can only have one token.")
        
        return self.term_frequencies[doc_id][token[0]] 

    def get_bm25_idf(self, term: str):
        # idx = InvertedIndex()
        #     idx.load()
        #     token = one_term_tokenize(term)
        #     movie_ls = idx.get_documents(token)
        return self.__token_idf(one_term_tokenize(term))
    def __token_idf(self, token):
        N = len(self.docmap)
        df = len(self.get_documents(token))
        return math.log((N - df + 0.5) / (df + 0.5) + 1)
    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b = BM25_B):
        tf = self.get_tf(doc_id,term)
        return self.__saturate_tf(doc_id, tf, self.__get_avg_doc_length(), k1, b)
    def __saturate_tf(self, doc_id, tf, avg_doc_length, k1=BM25_K1, b=BM25_B):
        doc_length = self.doc_lengths[doc_id]
        length_norm = 1 - b + b * (doc_length / avg_doc_length)
        tf_component = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return tf_component
    def bm25_search(self, query, limit):
        # These are already stemmed, so they must not be tokenized again: "wedding"
        # becomes "wed", which a second pass would drop as the stopword "we'd"
        tokens = tokenize_text(query)
        idfs = {token: self.__token_idf(token) for token in tokens}
        avg_doc_length = self.__get_avg_doc_length()
        scores = {}
        for key in self.docmap.keys():
            score = 0
            for token in tokens:
                tf = self.term_frequencies[key][token]
                score += self.__saturate_tf(key, tf, avg_doc_length) * idfs[token]
            scores[key] = score
        top_n_scores = sorted(scores.items(), reverse=True, key=lambda x: x[1])
        res= top_n_scores[:limit]
        format_res = []
        for doc_id,scores in res:
            title = self.docmap[doc_id]['title']
            format_res.append({
                "doc_id":doc_id,
                "title": title,
                "score":scores
            })
        return format_res

def one_term_tokenize(term):
    token = tokenize_text(term)
    if len(token) != 1:
        raise ValueError("Can only have one token.")
    return token[0]
def build_command():
    idx = InvertedIndex()
    idx.build()
    idx.save()
    # docs = idx.get_documents()
def bm25_command(query,limit):
    idx = InvertedIndex()
    idx.load()
    return idx.bm25_search(query,limit)

def bm25_idf_command(term):
    idx = InvertedIndex()
    idx.load()
    return (idx.get_bm25_idf(term))
def bm25_tf_command(doc_id,term,k1,b):
    idx = InvertedIndex()
    idx.load()
    return (idx.get_bm25_tf(doc_id,term,k1,b))   
def tf_command(doc_id,term):
    idx = InvertedIndex()
    idx.load()
    return (idx.get_tf(doc_id,term))
def idf_command(term):
    idx = InvertedIndex()
    idx.load()
    token = one_term_tokenize(term)
    movie_ls = idx.get_documents(token)
    total_doc_count = 5000
    term_match_doc_count = len(movie_ls)
    return (math.log((total_doc_count + 1) / (term_match_doc_count + 1)))
def tfidf_command(doc_id,term):
    tf = tf_command(doc_id,term)
    idf = idf_command(term)
    return tf*idf
def text_processing(txt):
    txt = txt.lower()
    txt = txt.translate(str.maketrans("","",string.punctuation))
    
    return txt
# fast and furious -> [fast,and, furious]
def tokenize_text(txt):
    stemmer = PorterStemmer()

    txt = text_processing(txt)
    stopwords = load_stopwords()
    stopwords_cleared=[]
    
    for stopword in stopwords:
        stopwords_cleared.append(text_processing(stopword))
    res = []
    def _filter(tok):
        if tok and tok not in stopwords_cleared:
            return True
        return False
    for tx in txt.split():
        if _filter(tx):
            res.append(stemmer.stem(tx))
    
    return res
    
def help_search(query,tokens):
    for ch in query:          
        for ch_2 in tokens:
            if ch in ch_2:
                return True
    return False
def movies_search(query, n_results=5)-> list:
    data = load_movies()
    idx = InvertedIndex()
    idx.load()

    query_processed = tokenize_text(query)
    seen = set()
    res = []
    for qt in query_processed:   
        match_doc_ids = idx.get_documents(qt)
        for match_doc_id in match_doc_ids:
            if match_doc_id in seen:
               continue
            seen.add(match_doc_id)
            res.append(idx.docmap[match_doc_id]['title'])
            if len(res) >= n_results:
                return res
    
    return res

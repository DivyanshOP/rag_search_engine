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

class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(set)
        self.docmap = {}
        self.term_frequencies = defaultdict(Counter)
        self.index_path = CACHE_PATH/'index.pkl'
        self.docmap_path = CACHE_PATH/'docmap.pkl'
        self.term_frequencies_path = CACHE_PATH/'term_frequencies.pkl'

    def __add_document(self, doc_id,text):
        tokens = tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        
        self.term_frequencies[doc_id].update(tokens)
        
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
    def load(self):
        try:
            with open(self.index_path,'rb') as f:
                self.index = pickle.load(f)
            with open(self.docmap_path,'rb') as f:
                self.docmap = pickle.load(f)
            with open(self.term_frequencies_path,'rb') as f:
                self.term_frequencies = pickle.load(f)
        except (FileNotFoundError, pickle.UnpicklingError):
            raise FileNotFoundError("File not found!")
    def get_tf(self,doc_id,term):
        token = tokenize_text(term)
        if len(token) != 1:
            raise ValueError("Can only have one token.")
        
        return self.term_frequencies[doc_id][token[0]] 

            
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

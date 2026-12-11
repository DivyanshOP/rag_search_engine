from lib.search_utils import load_movies
from lib.search_utils import load_stopwords
from nltk.stem import PorterStemmer

import string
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
def movies_search(query, n_results)-> list:
    
    data = load_movies()
    query_processed = tokenize_text(query)
    res = []
    for movie in data:
        if help_search(query_processed,tokenize_text(movie['title'])):
            res.append(movie['title'])
        if len(res) == n_results:
            break
    return res

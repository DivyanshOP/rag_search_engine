from lib.search_utils import load_movies
import string
def text_processing(txt):
    txt = txt.lower()
    puncs = string.punctuation
    for ch in txt:
        if ch in puncs:
            
    myTab = str.maketrans(puncs, "")

    txt = txt.translate(myTab)
    return txt
def movies_search(query, n_results)-> list:
    data = load_movies()
    res = []
    for movie in data:
        if query.lower() in movie['title'].lower():
            res.append(movie['title'])
        if len(res) == n_results:
            break
    return res
    
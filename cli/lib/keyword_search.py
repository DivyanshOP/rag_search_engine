from lib.search_utils import load_movies
import string
def text_processing(txt):
    txt = txt.lower()
    txt = txt.translate(str.maketrans("","",string.punctuation))
    txt_lst = txt.split()
    return txt_lst
# fast and furious -> [fast,and, furious]
def help_search(query,txt_lst):
    for ch in query:
        for ch_2 in txt_lst:
            if ch in ch_2:
                return True
    return False
def movies_search(query, n_results)-> list:
    data = load_movies()
    query_cleaned = text_processing(query)
    res = []
    for movie in data:
        if help_search(query_cleaned,text_processing(movie['title'])):
            res.append(movie['title'])
        if len(res) == n_results:
            break
    return res

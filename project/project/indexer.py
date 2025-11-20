# indexer.py
import os, json, re
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import pickle

CORPUS_DIR = "corpus"
INDEX_JSON = "index.json"
TFIDF_PKL = "tfidf_data.pkl"

def load_docs(corpus_dir=CORPUS_DIR):
    docs = []
    doc_ids = []
    for fname in sorted(os.listdir(corpus_dir)):
        if fname.lower().endswith(".html"):
            path = os.path.join(corpus_dir, fname)
            with open(path, "rb") as f:
                html = f.read()
            soup = BeautifulSoup(html, "lxml")
            text = soup.get_text(separator=" ", strip=True)
            docs.append(text)
            doc_ids.append(fname)
    return doc_ids, docs

def build_tfidf(docs):
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(docs)
    return vectorizer, X

def build_inverted_index(doc_ids, docs):
    inv = {}
    token_pattern = re.compile(r"\w+")
    for doc_id, text in zip(doc_ids, docs):
        tokens = [t.lower() for t in token_pattern.findall(text)]
        for pos, term in enumerate(tokens):
            inv.setdefault(term, {}).setdefault(doc_id, []).append(pos)
    inv_json = {term: [(doc, pos) for doc, pos in postings.items()] for term, postings in inv.items()}
    return inv_json

def main():
    doc_ids, docs = load_docs()
    vectorizer, X = build_tfidf(docs)
    inv_index = build_inverted_index(doc_ids, docs)

    with open(INDEX_JSON, "w", encoding="utf-8") as jf:
        json.dump(inv_index, jf, indent=2)
    with open(TFIDF_PKL, "wb") as pf:
        pickle.dump({"vectorizer": vectorizer, "matrix": X, "doc_ids": doc_ids}, pf)

if __name__ == "__main__":
    main()

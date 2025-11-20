# app.py
from flask import Flask, request, send_file, jsonify
import pandas as pd
import pickle, os
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

TFIDF_PKL = "tfidf_data.pkl"
OUTPUT_RESULTS = "results.csv"

app = Flask(__name__)

with open(TFIDF_PKL, "rb") as f:
    data = pickle.load(f)
vectorizer, doc_matrix, doc_ids = data["vectorizer"], data["matrix"], data["doc_ids"]

def validate_queries(df):
    return "query_id" in df.columns and "query_text" in df.columns

@app.route("/rank", methods=["POST"])
def rank():
    file = request.files.get("file")
    if file is None:
        return jsonify({"error": "No file uploaded"}), 400
    df = pd.read_csv(file)
    if not validate_queries(df):
        return jsonify({"error": "Invalid CSV format"}), 400

    top_k = int(request.args.get("k", 3))
    queries_tfidf = vectorizer.transform(df["query_text"].astype(str).tolist())
    sims = cosine_similarity(queries_tfidf, doc_matrix)

    rows = []
    for i, qid in enumerate(df["query_id"]):
        ranked = np.argsort(-sims[i])[:top_k]
        for rank, doc_idx in enumerate(ranked, 1):
            rows.append({"query_id": qid, "rank": rank, "document_id": doc_ids[doc_idx]})

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_RESULTS, index=False)
    return send_file(OUTPUT_RESULTS, as_attachment=True)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "docs": len(doc_ids)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)

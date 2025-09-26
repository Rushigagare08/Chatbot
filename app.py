import os
import json
import pickle
import faiss
import numpy as np
from flask import Flask, request, jsonify, render_template
from sentence_transformers import SentenceTransformer
from threading import Lock

# Paths
KB_PATH = "knowledge_base.json"
INDEX_PATH = "faiss.index"
META_PATH = "meta.pkl"

# Flask app
app = Flask(__name__)

# Model
model = SentenceTransformer("all-MiniLM-L6-v2")
index_lock = Lock()

# Load or build FAISS index
def load_or_build_index():
    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "rb") as f:
            meta = pickle.load(f)
        print("Loaded existing FAISS index and metadata.")
        return index, meta
    else:
        with open(KB_PATH, "r", encoding="utf-8") as f:
            kb = json.load(f)
        questions = list(kb.keys())
        answers = list(kb.values())
        embeddings = model.encode(questions, convert_to_numpy=True)
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype('float32'))
        meta = {"questions": questions, "answers": answers}
        faiss.write_index(index, INDEX_PATH)
        with open(META_PATH, "wb") as f:
            pickle.dump(meta, f)
        print("Built new index from knowledge_base.json.")
        return index, meta

index, meta = load_or_build_index()

def save_index_and_meta():
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(meta, f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"answer": "Please ask something."})

    q_emb = model.encode([question], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-12)

    with index_lock:
        k = 3
        D, I = index.search(q_emb.astype('float32'), k)

    best_idx = int(I[0][0])
    best_score = float(D[0][0])
    THRESHOLD = 0.55

    if best_score >= THRESHOLD:
        answer = meta["answers"][best_idx]
        source = meta["questions"][best_idx]
        return jsonify({"answer": answer, "source": source, "score": best_score})
    else:
        return jsonify({"answer": "Sorry, I don't know the answer to that yet.", "score": best_score})

@app.route("/add", methods=["POST"])
def add_entry():
    data = request.json
    question = data.get("question", "").strip()
    answer = data.get("answer", "").strip()
    if not question or not answer:
        return jsonify({"ok": False, "error": "question and answer required"}), 400

    with open(KB_PATH, "r", encoding="utf-8") as f:
        kb = json.load(f)
    kb[question] = answer
    with open(KB_PATH, "w", encoding="utf-8") as f:
        json.dump(kb, f, ensure_ascii=False, indent=2)

    q_emb = model.encode([question], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-12)

    with index_lock:
        index.add(q_emb.astype('float32'))
        meta["questions"].append(question)
        meta["answers"].append(answer)
        save_index_and_meta()

    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(debug=True)

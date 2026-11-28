
import os
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from rag_utils import retrieve, rag

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faiss_index")

rag_api = Flask("Aurora Stay API")

embeddings = HuggingFaceEmbeddings( 
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

def _params(data):
    return dict(
        query=data["query"],
        k=data.get("k", 2),
        model_name=data.get("model_name", "gemini-3.1-flash-lite")
    )

def _bad_request():
    return jsonify({"error": "Request body must be JSON containing a non-empty 'query'."}), 400

@rag_api.get("/")
def home():
    return "Welcome to the Aurora Stay RAG API!"

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    data = request.get_json(silent=True)
    if not data or not str(data.get("query", "")).strip():
        return _bad_request()

    query = data["query"]
    k = data.get("k", 2)
    chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    return jsonify({"query": query, "k": k, "relevant_chunks": chunks})

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    data = request.get_json(silent=True)
    if not data or not str(data.get("query", "")).strip():
        return _bad_request()

    p = _params(data)
    answer, chunks = rag(**p, vectorstore=vectorstore)
    return jsonify({**p, "relevant_chunks": chunks, "answer": answer})

@rag_api.post("/v1/answer")
def answer():
    data = request.get_json(silent=True)
    if not data or not str(data.get("query", "")).strip():
        return _bad_request()

    generated_answer, _ = rag(**_params(data), vectorstore=vectorstore)
    return jsonify({"answer": generated_answer})

if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860, debug=False)

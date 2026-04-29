from fastapi import FastAPI
from utils import load_pdf, create_embeddings, search

app = FastAPI(title="Vector Search API")

# Load data once
sentences = load_pdf("sample.pdf")
embeddings = create_embeddings(sentences)

@app.get("/")
def home():
    return {"message": "Vector Search API is running 🚀"}

@app.get("/search")
def search_api(query: str):
    results = search(query, sentences, embeddings)

    return {
        "query": query,
        "results": results
    }
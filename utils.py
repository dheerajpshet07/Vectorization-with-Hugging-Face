from sentence_transformers import SentenceTransformer, util
from PyPDF2 import PdfReader

# Load model once
model = SentenceTransformer("intfloat/e5-small-v2")

def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text()

    sentences = text.split("\n")
    sentences = [s.strip() for s in sentences if s.strip() != ""]
    sentences = ["passage: " + s for s in sentences]

    return sentences

def create_embeddings(sentences):
    return model.encode(sentences, convert_to_tensor=True)

def search(query, sentences, embeddings, top_k=3):
    query = "query: " + query
    query_embedding = model.encode(query, convert_to_tensor=True)

    scores = util.cos_sim(query_embedding, embeddings)

    results = []
    top_results = scores[0].topk(k=top_k)

    for score, idx in zip(top_results.values, top_results.indices):
        results.append({
            "text": sentences[idx],
            "score": float(score)
        })

    return results
from sentence_transformers import SentenceTransformer, util

# Load model
model = SentenceTransformer("intfloat/e5-small-v2")

# Sample data
sentences = [
    "Artificial intelligence is transforming the world.",
    "Machine learning enables computers to learn from data.",
    "Deep learning is a subset of machine learning.",
    "Natural language processing helps computers understand text.",
    "Neural networks are inspired by the human brain."
]

# IMPORTANT for E5 model
sentences = ["passage: " + s for s in sentences]

# Convert to embeddings
sentence_embeddings = model.encode(sentences, convert_to_tensor=True)

# Query
query = "How do machines learn from data?"
query = "query: " + query

query_embedding = model.encode(query, convert_to_tensor=True)

# Similarity
scores = util.cos_sim(query_embedding, sentence_embeddings)

# Top 3 results
top_k = 3
top_results = scores[0].topk(k=top_k)

print("\nQuery:", query)
print("\nTop Matches:\n")

for score, idx in zip(top_results.values, top_results.indices):
    print(sentences[idx], "| Score:", score.item())
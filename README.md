# Vectorization with Hugging Face (Task C)

## 🚀 Overview
This project implements semantic search using embeddings from Hugging Face.

We use the model:
- intfloat/e5-small-v2

The system:
1. Extracts text from a PDF
2. Converts text into embeddings
3. Compares a query using cosine similarity
4. Returns the most relevant sentences

---

## 🛠 Tech Stack
- Python
- Sentence Transformers
- Hugging Face
- FastAPI
- PyPDF2

---

## ⚙️ Setup Instructions

```bash
git clone https://github.com/dheerajpshet07/Vectorization-with-Hugging-Face.git
cd Vectorization-with-Hugging-Face

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
# rag_pipeline.py

# Handles:
# - PDF loading
# - Chunking
# - Embeddings
# - FAISS storage
# - Retrieval

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pypdf import PdfReader

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def load_pdf(file):
    """Extract text from PDF"""
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text


def chunk_text(text, chunk_size=500):
    """Split text into chunks"""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks


def create_embeddings(chunks):
    """Convert chunks to embeddings"""
    return model.encode(chunks)


def create_faiss_index(embeddings):
    """Store embeddings in FAISS"""
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index


def retrieve(query, chunks, index, k=3):
    """Retrieve top-k relevant chunks"""
    query_vector = model.encode([query])
    distances, indices = index.search(query_vector, k)
    return [chunks[i] for i in indices[0]]
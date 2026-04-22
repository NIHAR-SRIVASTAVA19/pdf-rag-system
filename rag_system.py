import pickle
import tiktoken
from numpy import ndarray
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from sentence_transformers import CrossEncoder

model = SentenceTransformer('all-MiniLM-L6-v2')


def create_chunks(clean_text: str):
    # Get tokenizer for embedding model
    enc = tiktoken.encoding_for_model("text-embedding-ada-002")

    # Convert text into tokens
    tokens = enc.encode(clean_text)

    chunk_size = 250   # max tokens per chunk
    overlap = 25       # shared tokens between chunks

    chunks = []

    # Move through tokens with overlap
    for i in range(0, len(tokens), chunk_size - overlap):
        chunk_tokens = tokens[i:i + chunk_size]  # take chunk slice
        chunks.append(enc.decode(chunk_tokens))  # convert back to text

    return chunks  # return all chunks



def create_embeddings(chunks: list):
    # Generate embeddings (vector representations) for all text chunks
    embeddings = model.encode(chunks)

    # Return embedding vectors
    return embeddings



def store_vectors(chunks: list, embeddings: ndarray):
    # Get embedding vector size
    dimension = len(embeddings[0])

    # Create FAISS index using L2 distance
    index = faiss.IndexFlatL2(dimension)

    # Add embeddings to the index
    index.add(np.array(embeddings))

    # Save FAISS index to file
    faiss.write_index(index, "my_index.faiss")

    # Save corresponding text chunks
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    # Confirmation message
    print(f"✅ chunks.pkl saved with {len(chunks)} chunks")



def search_vectors(query_embeddings: ndarray):
    # Load saved FAISS index
    index = faiss.read_index("my_index.faiss")

    # Load stored text chunks
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    # Search top 3 closest vectors
    distances, indices = index.search(query_embeddings, 5)

    # Get corresponding text chunks using returned indices
    retrieved = [chunks[i] for i in indices[0] if i != -1]

    # Return retrieved similar chunks
    return retrieved




# Load reranker model
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def retrieve_and_rerank(user_query, top_k_faiss=20, top_k_final=5):
    # ── Step 1: FAISS retrieval (fetch more than needed) ──
    query_embedding = model.encode([user_query])
    query_embedding = np.array(query_embedding).astype("float32")

    index = faiss.read_index("my_index.faiss")
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    distances, indices = index.search(query_embedding, top_k_faiss)
    candidate_chunks = [chunks[i] for i in indices[0] if i != -1]

    # ── Step 2: Rerank ────────────────────────────────────
    pairs = [(user_query, chunk) for chunk in candidate_chunks]
    scores = reranker.predict(pairs)

    # ── Step 3: Sort by score and take top_k_final ────────
    ranked = sorted(zip(scores, candidate_chunks), reverse=True)
    top_chunks = [chunk for _, chunk in ranked[:top_k_final]]

    return top_chunks
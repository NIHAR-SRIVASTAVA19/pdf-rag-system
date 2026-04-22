# PDG RAG SYSTEM: Agentic RAG Assistant 🤖📄

An advanced Retrieval-Augmented Generation (RAG) system that transforms static PDF documents into interactive knowledge bases. It leverages **Gemini 2.0 Flash** with **Agentic Tool Use** and **Reasoning (Thinking Mode)** to provide highly accurate, context-aware answers.



## 🌟 Key Features
* **Agentic Orchestration**: Uses Gemini's function-calling capabilities to autonomously decide when to read a PDF and when to retrieve chunks.
* **Deep Reasoning**: Integrated with `thinking_config` to allow the model to "think" through complex queries before responding.
* **Two-Stage Retrieval Pipeline**:
    * **Stage 1 (FAISS)**: Fast semantic search using `all-MiniLM-L6-v2` embeddings to find top candidates via L2 distance.
    * **Stage 2 (Cross-Encoder)**: High-precision reranking using `ms-marco-MiniLM-L-6-v2` to minimize hallucinations and ensure the most relevant context is provided to the LLM.
* **Token-Aware Chunking**: Uses `tiktoken` (cl100k_base) for precise text splitting, maintaining context integrity across chunks.

## 🛠️ Tech Stack
* **LLM**: Google Gemini 2.0 Flash
* **Orchestration**: Google Gen AI SDK (Python)
* **Vector Database**: FAISS (Facebook AI Similarity Search)
* **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
* **Reranker**: Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)
* **Text Processing**: PyPDF, Tiktoken, Regex

---


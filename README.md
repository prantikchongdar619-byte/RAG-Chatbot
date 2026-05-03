# RAG Chatbot — LangChain + Ollama

A full-featured Retrieval-Augmented Generation chatbot with:
- **Multi-format document upload** (PDF, DOCX, TXT, MD, CSV, JSON)
- **LangChain** pipelines for chunking, embedding, retrieval, and generation
- **Ollama llama3.2** as the local LLM
- **ChromaDB** as the persistent vector store
- **RAG Evaluation metrics** computed after every response
- **Gradio** chatbot UI with real-time metric display

---

## ⚙️ Setup

### 1. Install Ollama & pull models
```bash
# Install Ollama: https://ollama.com
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Run
```bash
python app.py
# Opens at http://localhost:7860
```

---

## 📊 Evaluation Metrics

| Metric | Description |
|---|---|
| **Faithfulness** | How grounded the answer is in the retrieved context (cosine similarity: answer ↔ context mean) |
| **Answer Relevance** | How well the answer addresses the question (cosine similarity: answer ↔ question) |
| **Context Relevance** | How relevant the retrieved chunks are to the question (avg cosine: each chunk ↔ question) |
| **Context Recall** | Proxy for coverage — what fraction of answer sentences are supported by context |
| **Answer–Context Similarity** | Direct semantic overlap between answer and retrieved context |
| **Latency** | End-to-end response time in seconds |
| **Chunks Retrieved** | Number of context chunks used (MMR retrieval, k=6) |

All embeddings are computed with `sentence-transformers/all-MiniLM-L6-v2` for evaluation (separate from the Ollama embedding model used for indexing).

---

## 🏗️ Architecture

```
User Question
     │
     ▼
History-Aware Retriever          ← condenses chat history + question → standalone query
     │
     ▼
ChromaDB MMR Retrieval (k=6)     ← fetches top-6 diverse chunks
     │
     ▼
Stuff Documents Chain            ← injects context into prompt
     │
     ▼
Ollama llama3.2                  ← generates answer
     │
     ▼
Answer + Evaluation Metrics
```

### Chunking Strategy
- **RecursiveCharacterTextSplitter**: chunk_size=512, overlap=64
- Separators: `\n\n`, `\n`, `. `, ` `, `` (graceful degradation)
- Content-hash deduplication prevents double-indexing same file

### Retrieval
- **MMR (Maximal Marginal Relevance)**: balances relevance + diversity
- `k=6` returned, `fetch_k=20` candidate pool

---

## 📂 Supported File Types

| Extension | Loader |
|---|---|
| `.pdf` | PyMuPDFLoader |
| `.docx` / `.doc` | Docx2txtLoader |
| `.txt` | TextLoader |
| `.md` | UnstructuredMarkdownLoader |
| `.csv` | CSVLoader |
| `.json` | JSONLoader (jq: `.`) |

---

## 💡 Tips
- Upload multiple documents — they all go into the same ChromaDB collection
- The vector store persists to `./chroma_db/` between sessions
- Chat history is kept for the last 10 turns for context-aware follow-ups
- Use "Clear Chat History" to reset without losing indexed documents

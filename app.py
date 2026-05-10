"""
DocuMind — RAG Chatbot with LangChain + Ollama
Hybrid BM25 + Vector Search | Multi-format docs | Evaluation metrics
"""

import os
import re
import json
import time
import hashlib
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

# LangChain imports
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

# Document loaders
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    Docx2txtLoader,
    TextLoader,
    JSONLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
)

# BM25
from rank_bm25 import BM25Okapi

# Sentence transformers for evaluation
from sentence_transformers import SentenceTransformer

import gradio as gr


# ─── Prompt Config ────────────────────────────────────────────────────────────

PROMPTS_FILE = "./prompts.json"

def load_prompts() -> dict:
    with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def get_active_prompt() -> dict:
    cfg = load_prompts()
    return cfg["versions"][cfg["active_version"]], cfg["active_version"]

def save_active_version(version: str):
    cfg = load_prompts()
    cfg["active_version"] = version
    with open(PROMPTS_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

def build_prompt(question: str, context_str: str, history_text: str) -> str:
    prompt_cfg, _ = get_active_prompt()
    prompt = f"""{prompt_cfg['system']}

    {prompt_cfg['context_prefix']}
    {context_str}

    """
    if history_text:
        prompt += f"{prompt_cfg['history_prefix']}{history_text}"

    prompt += f"{prompt_cfg['question_prefix']} {question}\n{prompt_cfg['answer_prefix']}"
    return prompt

# ─── Configuration ────────────────────────────────────────────────────────────

OLLAMA_MODEL     = "llama3.2"
EMBED_MODEL      = "nomic-embed-text"
EVAL_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR       = "./chroma_db"
CHUNK_SIZE       = 256
CHUNK_OVERLAP    = 40
TOP_K            = 12          # final chunks returned to LLM
BM25_WEIGHT      = 0.6        # weight for BM25 scores in fusion
VECTOR_WEIGHT    = 0.4        # weight for vector scores in fusion


# ─── Evaluation dataclass ─────────────────────────────────────────────────────

@dataclass
class EvalResult:
    faithfulness:       float = 0.0
    answer_relevance:   float = 0.0
    context_relevance:  float = 0.0
    context_recall:     float = 0.0
    answer_similarity:  float = 0.0
    latency_s:          float = 0.0
    retrieved_chunks:   int   = 0
    retrieval_method:   str   = "hybrid"


# ─── Hybrid Retriever ─────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Combines BM25 (keyword) + Vector (semantic) search via
    Reciprocal Rank Fusion (RRF) with configurable weights.
    """

    def __init__(self, vectorstore: Chroma, k: int = TOP_K):
        self.vectorstore = vectorstore
        self.k           = k
        self.bm25        = None
        self.bm25_chunks: List[Document] = []

    def _tokenize(self, text: str) -> List[str]:
        """Lowercase + split on non-alphanumeric for BM25."""
        return re.findall(r'\w+', text.lower())

    def build_bm25(self, chunks: List[Document]):
        """Rebuild BM25 index from all currently stored chunks."""
        self.bm25_chunks = chunks
        tokenized = [self._tokenize(c.page_content) for c in chunks]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None
        print(f"[BM25] Index built with {len(chunks)} chunks.")

    def _rrf_score(self, rank: int, c: float = 60) -> float:
        """Reciprocal Rank Fusion score."""
        return 1.0 / (c + rank)

    def retrieve(self, query: str) -> List[Document]:
        if not self.bm25_chunks:
            return []

        fetch_k = min(self.k * 3, len(self.bm25_chunks))

        # ── Vector search ─────────────────────────────────────────────────────
        vector_docs = self.vectorstore.similarity_search(query, k=fetch_k)
        vector_ids  = {id(d): i for i, d in enumerate(vector_docs)}  # doc → rank

        # ── BM25 search ───────────────────────────────────────────────────────
        query_tokens = self._tokenize(query)
        bm25_scores  = self.bm25.get_scores(query_tokens)
        bm25_ranked  = sorted(
            range(len(self.bm25_chunks)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:fetch_k]

        # ── Reciprocal Rank Fusion ─────────────────────────────────────────────
        # Map chunk content hash → (doc, fused_score)
        fused: Dict[str, Tuple[Document, float]] = {}

        # Vector scores
        for rank, doc in enumerate(vector_docs):
            cid = hashlib.md5(doc.page_content.encode()).hexdigest()
            fused[cid] = (doc, fused.get(cid, (doc, 0.0))[1] + VECTOR_WEIGHT * self._rrf_score(rank))

        # BM25 scores
        for rank, idx in enumerate(bm25_ranked):
            doc = self.bm25_chunks[idx]
            cid = hashlib.md5(doc.page_content.encode()).hexdigest()
            prev_score = fused.get(cid, (doc, 0.0))[1]
            fused[cid] = (doc, prev_score + BM25_WEIGHT * self._rrf_score(rank))

        # Sort by fused score descending, return top-k
        sorted_docs = sorted(fused.values(), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in sorted_docs[:self.k]]


# ─── RAG Pipeline ─────────────────────────────────────────────────────────────

class RAGChatbot:
    def __init__(self):
        self.llm            = ChatOllama(model=OLLAMA_MODEL, temperature=0)
        self.embeddings     = OllamaEmbeddings(model=EMBED_MODEL)
        self.eval_encoder   = SentenceTransformer(EVAL_EMBED_MODEL)
        self.vectorstore    = None
        self.hybrid         = None
        self.all_chunks: List[Document] = []
        self.chat_history: List = []
        self.ingested_files: List[str] = []
        self._init_vectorstore()

    def _init_vectorstore(self):
        import shutil
        if Path(CHROMA_DIR).exists():
            shutil.rmtree(CHROMA_DIR, ignore_errors=True)
        Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)

        self.vectorstore = Chroma(
            collection_name="rag_collection",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR,
        )
        self.all_chunks = []
        self.hybrid     = HybridRetriever(self.vectorstore, k=TOP_K)
        print(f"[RAG] Vector store ready — 0 chunks stored.")

    # ── Document ingestion ────────────────────────────────────────────────────

    def _load_document(self, file_path: str) -> List[Document]:
        ext = Path(file_path).suffix.lower()
 
        def load_pdf(p):
            import fitz  # pymupdf
            docs = []
            pdf = fitz.open(p)
            for i, page in enumerate(pdf):
                # Try normal text first
                text = page.get_text()
                # If text looks corrupted (spaces between every char), use OCR
                words = text.split()
                avg_word_len = sum(len(w) for w in words) / len(words) if words else 0
                if avg_word_len < 2:  # single characters = corrupted encoding
                    tp = page.get_textpage_ocr(flags=3, language="eng")
                    text = page.get_text(textpage=tp)
                text = re.sub(r'-\n', '', text)
                text = re.sub(r'\s+', ' ', text).strip()
                if text:
                    docs.append(Document(page_content=text, metadata={"source": p, "page": i}))
            pdf.close()
            return docs
 
        loaders = {
            ".pdf":  load_pdf,
            ".docx": lambda p: Docx2txtLoader(p).load(),
            ".doc":  lambda p: Docx2txtLoader(p).load(),
            ".txt":  lambda p: TextLoader(p, encoding="utf-8").load(),
            ".md":   lambda p: UnstructuredMarkdownLoader(p).load(),
            ".csv":  lambda p: CSVLoader(p).load(),
            ".json": lambda p: JSONLoader(p, jq_schema=".", text_content=False).load(),
        }
        loader_fn = loaders.get(ext)
        if not loader_fn:
            raise ValueError(f"Unsupported file type: {ext}")
        docs = loader_fn(file_path)
        for d in docs:
            d.metadata["source_file"] = Path(file_path).name
        return docs

    def ingest_file(self, file_path: str) -> Tuple[bool, str]:
        try:
            docs = self._load_document(file_path)
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
            chunks = splitter.split_documents(docs)

            existing_ids = set(
                m.get("chunk_id", "")
                for m in self.vectorstore._collection.get()["metadatas"]
            )
            new_chunks, new_ids = [], []
            for chunk in chunks:
                cid = hashlib.md5(chunk.page_content.encode()).hexdigest()
                if cid not in existing_ids:
                    chunk.metadata["chunk_id"] = cid
                    new_chunks.append(chunk)
                    new_ids.append(cid)

            if not new_chunks:
                return True, f"⚠️ All chunks already indexed for {Path(file_path).name}"

            # Add to ChromaDB (vector index)
            self.vectorstore.add_documents(new_chunks, ids=new_ids)

            # Add to BM25 index
            self.all_chunks.extend(new_chunks)
            self.hybrid.build_bm25(self.all_chunks)

            fname = Path(file_path).name
            if fname not in self.ingested_files:
                self.ingested_files.append(fname)
            return True, f"✅ Indexed **{len(new_chunks)}** new chunks from `{fname}`"
        except Exception as e:
            import traceback
            return False, f"❌ Error: {str(e)}\n{traceback.format_exc()}"

    # ── Chat ──────────────────────────────────────────────────────────────────

    def chat(self, question: str) -> Tuple[str, EvalResult, List[Document]]:
        if self.vectorstore._collection.count() == 0:
            return "⚠️ No documents indexed yet. Please upload some documents first.", EvalResult(), []

        t0 = time.time()

        # Hybrid retrieval: BM25 + Vector → RRF fusion
        context_docs = self.hybrid.retrieve(question)
        context_str  = "\n\n".join(d.page_content for d in context_docs)

        # Build history string (last 3 turns)
        history_text = ""
        for msg in self.chat_history[-6:]:
            if isinstance(msg, HumanMessage):
                history_text += f"Human: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_text += f"Assistant: {msg.content}\n"

        prompt = build_prompt(question, context_str, history_text)

        response = self.llm.invoke(prompt)
        answer   = response.content if hasattr(response, "content") else str(response)
        latency  = time.time() - t0

        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))
        if len(self.chat_history) > 20:
            self.chat_history = self.chat_history[-20:]

        eval_result = self._evaluate(question, answer, context_docs, latency)
        return answer, eval_result, context_docs

    def clear_history(self):
        self.chat_history = []

    def reset_vectorstore(self):
        """Reset collection and BM25 index — works on Windows."""
        try:
            client = self.vectorstore._client
            client.delete_collection("rag_collection")

            self.vectorstore = Chroma(
                collection_name="rag_collection",
                embedding_function=self.embeddings,
                persist_directory=CHROMA_DIR,
            )
            self.all_chunks     = []
            self.hybrid         = HybridRetriever(self.vectorstore, k=TOP_K)
            self.ingested_files = []
            self.chat_history   = []
            print("[RAG] Fresh vector store + BM25 index ready — 0 chunks.")
            return "✅ Vector store wiped. Ready for fresh documents."
        except Exception as e:
            import traceback
            print(traceback.format_exc())
            return f"❌ Error resetting store: {str(e)}"

    # ── Evaluation ────────────────────────────────────────────────────────────

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        a, b = a.flatten(), b.flatten()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0

    def _evaluate(self, question, answer, context_docs, latency) -> EvalResult:
        ctx_texts = [d.page_content for d in context_docs]
        if not ctx_texts:
            return EvalResult(latency_s=round(latency, 2))

        q_emb  = self.eval_encoder.encode(question)
        a_emb  = self.eval_encoder.encode(answer)
        c_embs = self.eval_encoder.encode(ctx_texts)
        c_mean = c_embs.mean(axis=0)

        answer_relevance  = max(0.0, self._cosine(q_emb, a_emb))
        context_relevance = float(np.mean([self._cosine(q_emb, ce) for ce in c_embs]))
        faithfulness      = max(0.0, self._cosine(a_emb, c_mean))
        answer_similarity = faithfulness

        sentences = [s.strip() for s in re.split(r'[.!?]', answer) if len(s.strip()) > 10]
        if sentences:
            s_embs = self.eval_encoder.encode(sentences)
            context_recall = float(np.mean([max(self._cosine(se, ce) for ce in c_embs) for se in s_embs]))
        else:
            context_recall = faithfulness

        return EvalResult(
            faithfulness=round(faithfulness, 4),
            answer_relevance=round(answer_relevance, 4),
            context_relevance=round(context_relevance, 4),
            context_recall=round(context_recall, 4),
            answer_similarity=round(answer_similarity, 4),
            latency_s=round(latency, 2),
            retrieved_chunks=len(context_docs),
            retrieval_method="hybrid (BM25 + Vector)",
        )


# ─── Prompt version helpers for UI ───────────────────────────────────────────

def get_version_choices():
    cfg = load_prompts()
    return [
        f"{v} — {cfg['versions'][v]['description']}"
        for v in cfg["versions"]
    ]

def get_current_version_label():
    cfg = load_prompts()
    v   = cfg["active_version"]
    return f"{v} — {cfg['versions'][v]['description']}"

def switch_prompt_version(choice: str):
    version = choice.split(" — ")[0].strip()
    save_active_version(version)
    cfg = load_prompts()
    system_text = cfg["versions"][version]["system"]
    return f"✅ Switched to **{version}**: _{cfg['versions'][version]['description']}_", system_text

def get_all_versions_display():
    cfg = load_prompts()
    lines = []
    active = cfg["active_version"]
    for v, data in cfg["versions"].items():
        marker = "✅ **active**" if v == active else ""
        lines.append(
            f"**{v}** {marker}\n"
            f"_{data['description']}_\n"
            "```\n"
            f"{data['system']}\n"
            "```"
        )
    return "\n\n---\n\n".join(lines)

# ─── Gradio UI ────────────────────────────────────────────────────────────────

bot = RAGChatbot()


def format_eval(ev: EvalResult) -> str:
    def bar(v, w=20):
        filled = int(v * w)
        color = "🟢" if v >= 0.7 else ("🟡" if v >= 0.4 else "🔴")
        return f"{color} {'█' * filled}{'░' * (w - filled)} {v:.2%}"

    return f"""### 📊 RAG Evaluation Metrics

| Metric | Score |
|---|---|
| 🎯 Faithfulness | `{ev.faithfulness:.4f}` |
| 💬 Answer Relevance | `{ev.answer_relevance:.4f}` |
| 📄 Context Relevance | `{ev.context_relevance:.4f}` |
| 🔁 Context Recall | `{ev.context_recall:.4f}` |
| 🔗 Answer–Context Similarity | `{ev.answer_similarity:.4f}` |
| ⚡ Latency | `{ev.latency_s}s` |
| 📦 Chunks Retrieved | `{ev.retrieved_chunks}` |
| 🔀 Retrieval Method | `{ev.retrieval_method}` |

**Faithfulness:** {bar(ev.faithfulness)}
**Answer Relevance:** {bar(ev.answer_relevance)}
**Context Relevance:** {bar(ev.context_relevance)}
**Context Recall:** {bar(ev.context_recall)}
"""


def format_context(docs: List[Document]) -> str:
    if not docs:
        return "_No context retrieved._"
    out = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source_file", "unknown")
        snippet = d.page_content[:400] + ("..." if len(d.page_content) > 400 else "")
        out.append(f"**Chunk {i}** — `{src}`\n\n{snippet}")
    return "\n\n---\n\n".join(out)


def bot_status():
    try:
        count = bot.vectorstore._collection.count() if bot.vectorstore else 0
    except Exception:
        count = 0
    files = ", ".join(bot.ingested_files) if bot.ingested_files else "None"
    return f"**Chunks:** {count} | **Files:** {files}"


def upload_docs(files):
    if not files:
        return "_No files selected._", bot_status()
    msgs = []
    for f in files:
        ok, msg = bot.ingest_file(f.name)
        msgs.append(msg)
    return "\n\n".join(msgs), bot_status()


def respond(message, history, show_context):
    if not message.strip():
        return history, "", "", gr.update(value="")
    try:
        answer, ev, ctx_docs = bot.chat(message)
    except Exception as e:
        import traceback
        answer   = f"❌ Error: {str(e)}"
        ev       = EvalResult()
        ctx_docs = []
        print(traceback.format_exc())

    if history is None:
        history = []
    history = list(history)
    history.append({"role": "user",      "content": message})
    history.append({"role": "assistant", "content": answer})

    eval_md = format_eval(ev)
    ctx_md  = format_context(ctx_docs) if show_context else "_Context display disabled._"
    return history, eval_md, ctx_md, gr.update(value="")


def clear_chat():
    bot.clear_history()
    return [], "", "", gr.update(value="")


def reset_db():
    msg   = bot.reset_vectorstore()
    files = ", ".join(bot.ingested_files) if bot.ingested_files else "None"
    status = f"**Chunks:** 0 | **Files:** {files}"
    return msg, status, [], "_Evaluation metrics will appear here._", "_Retrieved context will appear here._", gr.update(value="")


# ─── Build Gradio interface ───────────────────────────────────────────────────

with gr.Blocks(title="RAG Assistant") as demo:

    gr.Markdown("# 🧠 RAG Assistant\n*LangChain · Ollama llama3.2 · ChromaDB · BM25 + Vector Hybrid Search*")

    with gr.Tabs():
      with gr.Tab("💬 Chat"):
       with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📂 Upload Documents")
            file_upload = gr.File(
                label="PDF / DOCX / TXT / MD / CSV / JSON",
                file_count="multiple",
                file_types=[".pdf", ".docx", ".doc", ".txt", ".md", ".csv", ".json"],
            )
            upload_btn = gr.Button("Ingest Documents", variant="primary")
            upload_msg = gr.Markdown("_No files uploaded yet._")
            status_box = gr.Markdown(bot_status())

            gr.Markdown("### ⚙️ Settings")
            show_ctx  = gr.Checkbox(label="Show retrieved context", value=True)
            clear_btn = gr.Button("🗑️ Clear Chat History", variant="secondary")
            reset_btn = gr.Button("💣 Reset Vector Store", variant="stop")

        with gr.Column(scale=2):
            chatbot   = gr.Chatbot(label="Chat", height=420)
            msg_input = gr.Textbox(
                placeholder="Ask anything about your documents…",
                label="Your question",
                lines=2,
            )
            send_btn  = gr.Button("Send ➤", variant="primary")

    with gr.Row():
        with gr.Column():
            eval_out = gr.Markdown("_Evaluation metrics will appear here._")
        with gr.Column():
            ctx_out  = gr.Markdown("_Retrieved context will appear here._")

        with gr.Tab("🗂️ Prompt Manager"):
            gr.Markdown("### Switch Prompt Version")
            version_dropdown = gr.Dropdown(
                choices=get_version_choices(),
                value=get_current_version_label(),
                label="Active Prompt Version",
            )
        switch_btn    = gr.Button("Apply Version", variant="primary")
        switch_status = gr.Markdown("")
        system_preview = gr.Textbox(label="System Prompt Preview", lines=4, interactive=False,
                                    value=get_active_prompt()[0]["system"])

        gr.Markdown("---")
        gr.Markdown("### All Versions")
        all_versions_md = gr.Markdown(get_all_versions_display())

        gr.Markdown("---")
        gr.Markdown("### ➕ Add New Version")
        gr.Markdown("Edit `prompts.json` directly to add new versions, then restart the app.")
        gr.Markdown("""```json
{
  "v4": {
    "description": "My custom prompt",
    "system": "You are ...",
    "context_prefix": "Context:",
    "history_prefix": "Chat History:",
    "question_prefix": "Question:",
    "answer_prefix": "Answer:"
  }
}
```""")

    upload_btn.click(upload_docs, [file_upload], [upload_msg, status_box])
    send_btn.click(respond, [msg_input, chatbot, show_ctx], [chatbot, eval_out, ctx_out, msg_input])
    msg_input.submit(respond, [msg_input, chatbot, show_ctx], [chatbot, eval_out, ctx_out, msg_input])
    clear_btn.click(clear_chat, [], [chatbot, eval_out, ctx_out, msg_input])
    reset_btn.click(reset_db,   [], [upload_msg, status_box, chatbot, eval_out, ctx_out, msg_input])
    switch_btn.click(switch_prompt_version, [version_dropdown], [switch_status, system_preview])


if __name__ == "__main__":
    demo.launch(server_port=7860, share=False)
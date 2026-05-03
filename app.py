"""
RAG Chatbot with LangChain + Ollama
Multi-format document support + evaluation metrics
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

# Sentence transformers for evaluation
from sentence_transformers import SentenceTransformer

import gradio as gr


# ─── Configuration ────────────────────────────────────────────────────────────

OLLAMA_MODEL     = "llama3.2"
EMBED_MODEL      = "nomic-embed-text"
EVAL_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR       = "./chroma_db"
CHUNK_SIZE       = 512
CHUNK_OVERLAP    = 64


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


# ─── RAG Pipeline ─────────────────────────────────────────────────────────────

class RAGChatbot:
    def __init__(self):
        self.llm           = ChatOllama(model=OLLAMA_MODEL, temperature=0)
        self.embeddings    = OllamaEmbeddings(model=EMBED_MODEL)
        self.eval_encoder  = SentenceTransformer(EVAL_EMBED_MODEL)
        self.vectorstore   = None
        self.retriever     = None
        self.chat_history: List = []
        self.ingested_files: List[str] = []
        self._init_vectorstore()

    def _init_vectorstore(self):
        import shutil
        # Always start fresh — delete any existing chroma_db on startup
        if Path(CHROMA_DIR).exists():
            shutil.rmtree(CHROMA_DIR, ignore_errors=True)
        Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)

        self.vectorstore = Chroma(
            collection_name="rag_collection",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_DIR,
        )
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 6},
        )
        count = self.vectorstore._collection.count()
        print(f"[RAG] Vector store ready — {count} chunks stored.")

    # ── Document ingestion ────────────────────────────────────────────────────

    def _load_document(self, file_path: str) -> List[Document]:
        ext = Path(file_path).suffix.lower()
        loaders = {
            ".pdf":  lambda p: PyMuPDFLoader(p).load(),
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

            self.vectorstore.add_documents(new_chunks, ids=new_ids)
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

        # Retrieve relevant chunks
        context_docs = self.retriever.invoke(question)
        context_str  = "\n\n".join(d.page_content for d in context_docs)

        # Build history string (last 3 turns)
        history_text = ""
        for msg in self.chat_history[-6:]:
            if isinstance(msg, HumanMessage):
                history_text += f"Human: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_text += f"Assistant: {msg.content}\n"

        # Compose prompt as a plain string — avoids all message format issues
        prompt = (
            "You are an expert assistant. "
            "Use ONLY the context below to answer. "
            "If the answer is not in the context, say you don't know.\n\n"
            f"Context:\n{context_str}\n\n"
        )
        if history_text:
            prompt += f"Chat History:\n{history_text}\n"
        prompt += f"Question: {question}\nAnswer:"

        response = self.llm.invoke(prompt)
        answer   = response.content if hasattr(response, "content") else str(response)
        latency  = time.time() - t0

        # Store history
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))
        if len(self.chat_history) > 20:
            self.chat_history = self.chat_history[-20:]

        eval_result = self._evaluate(question, answer, context_docs, latency)
        return answer, eval_result, context_docs

    def clear_history(self):
        self.chat_history = []

    def reset_vectorstore(self):
        """Reset by deleting and recreating the collection — works on Windows."""
        try:
            # Get the underlying chromadb client and delete the collection by name
            client = self.vectorstore._client
            client.delete_collection("rag_collection")

            # Recreate fresh collection
            self.vectorstore = Chroma(
                collection_name="rag_collection",
                embedding_function=self.embeddings,
                persist_directory=CHROMA_DIR,
            )
            self.retriever = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 6},
            )
            self.ingested_files = []
            self.chat_history   = []
            count = self.vectorstore._collection.count()
            print(f"[RAG] Fresh vector store ready — {count} chunks.")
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
        )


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
    msg = bot.reset_vectorstore()
    # Force status to re-read after reset
    files = ", ".join(bot.ingested_files) if bot.ingested_files else "None"
    status = f"**Chunks:** 0 | **Files:** {files}"
    return msg, status, [], "_Evaluation metrics will appear here._", "_Retrieved context will appear here._", gr.update(value="")


# ─── Build Gradio interface ───────────────────────────────────────────────────

with gr.Blocks(title="RAG Chatbot") as demo:

    gr.Markdown("# 🔍 RAG Chatbot\n*LangChain · Ollama llama3.2 · ChromaDB · Evaluation*")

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
            clear_btn  = gr.Button("🗑️ Clear Chat History", variant="secondary")
            reset_btn  = gr.Button("💣 Reset Vector Store", variant="stop")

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

    upload_btn.click(upload_docs, [file_upload], [upload_msg, status_box])

    send_btn.click(
        respond,
        [msg_input, chatbot, show_ctx],
        [chatbot, eval_out, ctx_out, msg_input],
    )
    msg_input.submit(
        respond,
        [msg_input, chatbot, show_ctx],
        [chatbot, eval_out, ctx_out, msg_input],
    )
    clear_btn.click(clear_chat, [], [chatbot, eval_out, ctx_out, msg_input])
    reset_btn.click(reset_db,   [], [upload_msg, status_box, chatbot, eval_out, ctx_out, msg_input])


if __name__ == "__main__":
    demo.launch(server_port=7860, share=False)
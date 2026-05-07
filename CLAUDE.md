# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires `ANTHROPIC_API_KEY` in `.env`.

## Commands

```bash
# Step 1 — build the vector DB from data/resume.pdf (run once, or after updating the PDF)
python ingest.py

# Step 2 — launch the chat app
streamlit run app.py
```

No lint or test setup exists in this project.

## Architecture

This is a two-phase RAG pipeline that lets users chat with a resume.

**Ingestion (`ingest.py`)** — run once (or after changing the PDF):
- Loads `data/resume.pdf` via `PyPDFLoader`
- Splits into small chunks (200 chars, 100 overlap) to improve retrieval precision
- Embeds with `BAAI/bge-small-en-v1.5` (local HuggingFace model, no API key needed)
- Persists the vector store to `./chroma_db` (ChromaDB)

**Chat app (`app.py`)** — the Streamlit frontend:
- Loads the persisted `./chroma_db` and the same embedding model at startup via `@st.cache_resource`
- Uses a LangChain `RetrievalQA` chain: retrieves the top-5 chunks, then sends them as context to `claude-sonnet-4-6` (max 1024 tokens)
- Sidebar buttons inject questions via `st.session_state.trigger_question` + `st.rerun()` to avoid the one-render delay that would occur if the input were processed inline

The ChromaDB directory is the artifact that connects the two phases — if it's missing or stale, re-run `ingest.py`.

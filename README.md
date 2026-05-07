# Portfolio RAG Chatbot

A learning project exploring how to build a Retrieval-Augmented Generation (RAG) pipeline using open-source and cloud tools. The app lets you chat with a resume — ask questions about experience, projects, and skills, and get answers grounded in the actual document.

## What this project covers

| Technology | Role |
|---|---|
| **LangChain RetrievalQA** | Orchestrates the retrieve → prompt → answer chain |
| **HuggingFace Embeddings** (`BAAI/bge-small-en-v1.5`) | Converts text chunks into vectors locally (no API key needed) |
| **ChromaDB** | Persistent local vector store for similarity search |
| **Streamlit** | Fast MVP web UI with chat interface and sidebar |
| **Claude (Anthropic)** | LLM that answers questions using retrieved context |

## How it works

```
data/resume.pdf
      │
      ▼
 ingest.py          ← run once to build the vector DB
  • load PDF
  • chunk text (200 chars, 100 overlap)
  • embed with HuggingFace
  • persist to ./chroma_db
      │
      ▼
  chroma_db/        ← local vector store (gitignored)
      │
      ▼
   app.py           ← Streamlit chat app
  • load chroma_db + embedding model
  • user asks a question
  • retrieve top-5 relevant chunks
  • send chunks + question to Claude
  • display answer with source snippets
```

## Setup

```bash
# 1. clone and create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. add your Anthropic API key
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY

# 4. build the vector database (run once, or after updating the PDF)
python ingest.py

# 5. launch the app
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Project structure

```
portfolio-rag/
├── data/
│   └── resume.pdf        # source document
├── chroma_db/            # generated — gitignored
├── app.py                # Streamlit chat interface
├── ingest.py             # one-time ingestion script
├── requirements.txt
├── .env.example
└── .env                  # gitignored
```

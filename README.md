# Advanced Local RAG

A production-oriented, local-first Python RAG service for PDF, DOCX, TXT, Markdown, and CSV knowledge bases. It combines structure-aware chunking, an incremental SHA-256 manifest, deterministic fallback embeddings, Qdrant-compatible persistence, lexical/BM25/vector retrieval, reciprocal-rank fusion, soft domain relevance, query expansion, context budgeting, and citation validation.

## Quick start (no API key)

```bash
cd advanced_rag
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
mkdir -p knowledge
cp .env.example .env
python main.py --knowledge ./knowledge
python main.py --knowledge ./knowledge --query "What does the documentation say?"
```

The default `lexical` embedding and `none` LLM provider are deterministic/offline and need no network. With no LLM configured, the service safely reports that an answer cannot be generated while still returning retrieved evidence and citations. To answer with a model, set `RAG_LLM_PROVIDER=openai` (or `nvidia`, using an OpenAI-compatible `RAG_API_BASE`) and `OPENAI_API_KEY`; Gemini uses `RAG_LLM_PROVIDER=gemini` and `GEMINI_API_KEY`.

## API and UI

```bash
python main.py --knowledge ./knowledge --serve
curl -X POST localhost:8000/ingest
curl -X POST localhost:8000/chat -H 'content-type: application/json' -d '{"message":"your question"}'
# /query is retained as a backwards-compatible alias
streamlit run advanced_rag/ui.py # or use `python main.py --knowledge ./knowledge --ui`
```

For the UI command, Streamlit's normal entrypoint is `streamlit run advanced_rag/ui.py`; the module's `run()` function is also available for embedding. Docker: `cp .env.example .env && docker compose up --build`; knowledge is mounted read-only and `.rag_data` is a named persistent volume.

## Architecture

* `ingestion/`: recursive scanner, loaders, manifest, and heading/paragraph-aware chunking.
* `profiling.py`: vocabulary profile and soft domain score. Domain signal never rejects a query; retrieval always runs.
* `embeddings.py`: sentence-transformers when requested/installed, otherwise deterministic hashed lexical vectors.
* `vector_store.py`: durable JSON local mode and Qdrant adapter surface.
* `retrieval.py`: exact, keyword, BM25, vector, RRF, reranking, one-round expansion, and small-KB-safe behavior.
* `context.py`, `answering.py`, `evaluation.py`: compressed evidence assembly, source labels, grounded prompting, and citation checks.
* `api.py`, `ui.py`, `cli.py`: FastAPI, optional Streamlit, and command-line interfaces.

Configuration is environment-based (see `.env.example`) and a reference YAML is in `configs/default.yaml`. Incremental ingestion only processes changed files; use `--force` 
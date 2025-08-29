
# Medical Assistant RAG — Safer Clinical Q&A with Source-Grounded LLMs

## Project Overview
This project builds a **Retrieval‑Augmented Generation (RAG)** pipeline for a medical Q&A assistant. The goal is to
reduce hallucinations and improve **groundedness** by retrieving authoritative passages (Merck Manuals) and feeding
them to a compact LLM (Mistral 7B Instruct) for answer generation.

**Why RAG for healthcare?** In clinical contexts, correctness and traceability matter. Pure LLM Q&A can invent facts;
RAG constrains answers to verified sources and returns citations, improving safety and trust.

## Business Problem
LLMs are powerful but **unreliable without source grounding**, especially for domain questions. In healthcare apps,
answers must be accurate, consistent, and tied to reputable references. We implement RAG and evaluate **groundedness**
and **relevance** to select safe defaults for deployment.

## Data
- **Source:** Merck Manual PDFs / text (patient & professional handbooks).
- **Preparation:** Chunked with `CharacterTextSplitter` (chunk_size=512, overlap=20) and embedded.
- **Embeddings:** `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`.
- **Vector store:** **Chroma** with `similarity` search (typical retriever `k ∈ {2,3}`).
- **Note:** PDFs are large (4,000+ pages across 23 sections). Store data outside the repo.

## Methods
1. **Baseline LLM QA** (no retrieval) with prompt variants (instructional, conversational, contextual).
2. **Prompt engineering** to improve context‑sensitivity.
3. **RAG pipeline**: `Retriever (Chroma + HF embeddings)` → `LLM (Mistral 7B Instruct)`.
4. **Evaluation** with tailored prompts for **Groundedness** (uses sources?) and **Relevance** (answers the question?).

## Models & Parameters
- **LLM:** `TheBloke/Mistral-7B-Instruct-v0.2-GGUF` (tested with llama.cpp/gguf runtimes).
  - Common settings: `n_ctx=4096`, `n_gpu_layers=38`, `n_batch=512`
- **Baseline QA parameter grids** (examples):
  - Combo #1: `max_tokens=128, temperature=0.0, top_p=0.95, top_k=50`
  - Combo #2: `max_tokens=128, temperature=0.5, top_p=0.95, top_k=50`
  - Combo #3: `max_tokens=256, temperature=0.0, top_p=0.95, top_k=50`
  - Combo #4: `max_tokens=256, temperature=0.5, top_p=0.95, top_k=50`
  - Combo #5: `max_tokens=256, temperature=0.7, top_p=0.95, top_k=50`
- **RAG retriever grid** (examples):
  - `k=3` with the above decoding combos (top_k/top_p/temp) — best observed: **Combo #3** (k=3, max_tokens=256, temperature=0.0).

## Findings (Summary)
- **RAG > vanilla LLM** on both groundedness and relevance across clinical queries.
- **Mistral 7B Instruct + prompt tuning** gave stable, concise outputs.
- **Chunking & retriever** settings materially affect quality (512/overlap=20; `k=2–3` best trade‑off).
- When two combos tie in scores, prefer the one with **longer max_tokens** (more complete answers).

## How to Run (local)
```bash
# 1) Environment
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

# 2) Download data (outside repo)
#  - Put PDFs under ./data_raw/ (not committed) then run the ingestion script

# 3) Ingest & index
python src/ingest.py  --pdf_dir ./data_raw  --persist_dir ./chroma_db

# 4) Launch QA
python src/qa_app.py  --persist_dir ./chroma_db  --k 3  --max_tokens 256 --temperature 0.0
```

## Repository Structure
```
medical-assistant-rag/
├─ data_raw/             # large PDFs kept out of version control
├─ chroma_db/            # persisted vector store (gitignored)
├─ notebooks/
│  └─ Healthcare_Application_NLP_RAG_Project.ipynb
├─ reports/
│  └─ Healthcare_Application_NLP_RAG_Project.pdf
├─ src/
│  ├─ ingest.py          # parse → chunk → embed → persist to Chroma
│  ├─ retriever.py       # Chroma retriever wrapper
│  ├─ llm.py             # Mistral 7B loader / runtime shim
│  └─ qa_app.py          # end-to-end QA CLI / API
├─ README.md
├─ requirements.txt
└─ LICENSE
```

## Notes on Safety & Evaluation
- **Evaluation prompts** score **Groundedness** and **Relevance** per‑query across parameter sets.
- RAG runs showed **consistently higher groundedness**; non‑RAG answers sometimes drifted.
- For production, log **citations** and store **source spans** used to answer each question.

## License & Attribution
- Use Merck Manual data per its terms. This repo includes **code only** and excludes the PDFs.
- Model & embeddings are subject to their respective licenses.

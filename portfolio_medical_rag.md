
# Medical Assistant RAG — Reducing Hallucinations in Healthcare QA

## Summary (for Portfolio)
I built a Retrieval‑Augmented Generation (RAG) pipeline that grounds LLM answers in the **Merck Manual**, improving
**groundedness** and **relevance** vs. a vanilla LLM. The system uses **Chroma** as a vector store, **HuggingFace embeddings**,
and a compact **Mistral 7B Instruct** model. We tested multiple prompt/decoding settings and retriever `k`, selecting the
best configuration using evaluation prompts.

### Why it matters
Healthcare QA must be **accurate and traceable**. RAG constrains answers to trusted sources and returns citations, reducing
hallucinations and supporting safer clinical decision support.

### Highlights
- Baseline LLM QA + prompt engineering; then **RAG** with Chroma + `paraphrase-multilingual-mpnet-base-v2`
- Chunking: size **512**, overlap **20**; Retriever: **k=2–3**
- Best config: **k=3, max_tokens=256, temperature=0.0** (more complete answers with strong groundedness)
- Structured **groundedness** and **relevance** evaluation; RAG outperformed vanilla across diverse clinical queries

### Tech & Workflow
- LangChain, ChromaDB, Sentence‑Transformers, Transformers, PyTorch
- Pipeline: ingest (parse → chunk → embed) → retrieve (k) → generate (LLM) → evaluate (prompts)
- Notebook + small scripts to reproduce the pipeline end‑to‑end

### Deliverables
- Notebook with experiments and tables
- PDF slides summarizing approach & results
- GitHub repo with README, `requirements.txt`, and runnable scripts

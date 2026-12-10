# Enterprise Knowledge Assistant with Advanced RAG

IIT Patna – USDC GenAI Development Program, Final Evaluation, **Project 2**.

An employee help-desk chatbot for a fictional company, **Nimbus Technologies**. It answers questions from local
company documents (leave, HR handbook, IT security, travel, benefits, code of conduct, FAQ) using hybrid search,
reranking, conversation memory, source citations and hallucination guards, with a Streamlit chat UI.
Everything runs locally and free: local embeddings, a local reranker and a local LLM through Ollama.

## Architecture

```
Documents (data/docs: .pdf .docx .txt .md)
   ↓  src/loaders.py        Document loader (pypdf, python-docx, text); bad files are logged and skipped
Chunking                    src/chunking.py   RecursiveCharacterTextSplitter (500 chars, 80 overlap)
   ↓
Embeddings                  src/vectorstore.py  all-MiniLM-L6-v2 (HuggingFace, local, normalized)
   ↓
Vector Store                FAISS, saved to data/index (rebuilt automatically when documents change)
   ↓
Query ─ (follow-up rewrite with memory: "What about carry-forward?" → "... carrying over unused annual leave?")
   ├── Vector Search  (FAISS, top 8)          src/retrieval.py
   └── Keyword Search (BM25, top 8)
   ↓
Hybrid Results              Reciprocal Rank Fusion (RRF, k=60)
   ↓
Reranking                   Cross-encoder ms-marco-MiniLM-L-6-v2, keep top 4
   ↓
Relevance guard             best score < -4  → "information not found" (LLM is not called)
   ↓
LLM + Memory                src/pipeline.py, src/memory.py, src/prompts.py  (Ollama llama3.2:3b by default)
   ↓
Grounded Answer + Sources
   ↓
Streamlit UI                app.py
```

| Requirement (brief) | Where it is implemented |
|---|---|
| 1. Ingestion: local folder, ≥2 formats, chunking, embeddings, local vector DB | `loaders.py` (PDF, DOCX, TXT, MD), `chunking.py`, `vectorstore.py` (FAISS) |
| 2. Basic semantic retrieval | `HybridRetriever.vector_search` |
| 3. Hybrid search (vector + BM25, combined) | `HybridRetriever.search` – weighted RRF fusion |
| 4. Reranking after retrieval | `retrieval.rerank` – cross-encoder |
| 5. Conversational memory | `memory.py` (LangChain chat history, last 6 turns) + question condensing in `pipeline.condense_question` |
| 6. Source citations | `RagAnswer.sources` → "Sources:" list and passages in the UI |
| 7. Streamlit UI: chat, history, clear/reset, sources, errors | `app.py` |
| 8. Hallucination handling | grounding system prompt + `NOT_FOUND` token + rerank-score guard |

### Design decisions
- **Hybrid with RRF:** vector search finds paraphrases ("carrying over"), BM25 finds exact terms ("VPN", "INR 9,000").
  RRF merges them by rank, so the two different score scales don't have to be normalized.
- **Cross-encoder reranking:** reads the query and passage together, which is more precise than embedding
  similarity. Its score also gives a calibrated "is anything relevant?" signal for the hallucination guard.
- **Hallucination mitigation in three layers:**
  1. No retrieved chunk passes the relevance threshold → fixed "not found" reply, and the LLM is not called.
  2. The prompt tells the model to answer only from the context, else output `NOT_FOUND`.
  3. Temperature is 0.
- **Memory:** follow-ups are rewritten into standalone questions before retrieval. A code check rejects
  rewrites that drop the user's new keywords; small local models sometimes drift to an earlier topic.
- **LLM choice (`LLM_PROVIDER=auto`):** uses Gemini if `GOOGLE_API_KEY` is set, else OpenAI if `OPENAI_API_KEY`
  is set, else local Ollama. If none is available it falls back to an extractive mode that returns the best matching
  sentences, so the app never breaks.

## Project structure
```
enterprise-rag/
├── app.py                     Streamlit UI
├── start.ps1                  One-click start (starts Ollama + UI)
├── src/
│   ├── config.py              All settings (env-overridable)
│   ├── loaders.py             Document loaders
│   ├── chunking.py            Text splitting
│   ├── vectorstore.py         Embeddings + FAISS index (persisted)
│   ├── retrieval.py           BM25, hybrid RRF fusion, cross-encoder reranking
│   ├── memory.py              Conversation memory
│   ├── prompts.py             Prompts (grounding, condensing)
│   ├── llm.py                 LLM provider selection
│   └── pipeline.py            End-to-end RAG orchestration
├── data/docs/                 Sample input documents (7 files, 4 formats)
├── scripts/generate_sample_docs.py   Recreates the sample documents
├── scripts/run_demo.py        Scripted CLI demo → sample_output/demo_transcript.md
├── sample_output/             Sample output transcript
└── tests/                     pytest: pipeline + headless UI tests
```

## Setup (Windows)
Prerequisites: Python 3.10+ and [Ollama](https://ollama.com).
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
ollama pull llama3.2:3b                         # ~2 GB local LLM
.\.venv\Scripts\python scripts\generate_sample_docs.py   # only if data/docs is empty
```
Optional: copy `.env.example` to `.env` and set `GOOGLE_API_KEY` or `OPENAI_API_KEY` to use a cloud LLM.

## Run
```powershell
.\start.ps1                                    # or: .\.venv\Scripts\python -m streamlit run app.py
```
Open http://localhost:8501. The first start downloads the embedding and reranker models (~100 MB) and builds the index.

Other commands:
```powershell
.\.venv\Scripts\python scripts\run_demo.py     # scripted multi-turn demo, writes sample_output/demo_transcript.md
.\.venv\Scripts\python -m pytest -q            # tests
```

## Using your own documents
Put `.pdf`, `.docx`, `.txt` or `.md` files in `data/docs/` and click **Re-index documents** in the sidebar
(the index also rebuilds automatically on the next start if files changed).

## Sample questions
| Question | Expected behaviour |
|---|---|
| What is the leave policy? → What about carry-forward? → And sick leave? | Memory resolves the follow-ups; source `Leave_Policy.pdf` |
| How do I reset my VPN password? | `IT_Security_Policy.pdf` |
| What is the hotel limit for metro cities? | INR 9,000, `Travel_Policy.pdf` |
| What is the notice period after confirmation? | 60 days, `Employee_Handbook.docx` |
| Who won the cricket world cup? / pet insurance? | "I could not find this information…" and no sources |

See `sample_output/demo_transcript.md` for real output.

## Limitations
- A 3B local model is fast on a laptop CPU but less fluent than cloud models; set an API key for better answers.
- The relevance thresholds (`MIN_RERANK_SCORE`, `SUPPORT_MIN_SCORE`) are tuned for the sample documents.
- Memory is per browser session and is not saved to disk.

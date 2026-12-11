# Enterprise Knowledge Assistant with Advanced RAG

IIT Patna – USDC GenAI Development Program, Final Evaluation, **Project 2**.

An employee help-desk chatbot for a fictional company, **Nimbus Technologies**. Employees ask questions in a
Streamlit chat. The assistant answers only from local company documents (leave policy, HR handbook, IT security,
travel, benefits, code of conduct, FAQ) and shows the source file for every answer. Questions the documents
don't cover get "I could not find this information".

Built in Python with **LangChain + LangGraph**. It runs **fully locally and free**: a local LLM through **Ollama**,
local Hugging Face embedding and reranking models, and a local **FAISS** vector store. OpenAI or Gemini can be
used instead by setting an API key, but they are not required.

---

## 1. Architecture

```
Documents (data/docs: .pdf .docx .txt .md)
   ↓  LangChain loaders: PyPDFLoader, Docx2txtLoader, TextLoader          src/loaders.py
Chunking: RecursiveCharacterTextSplitter (500 chars, 80 overlap)           src/chunking.py
   ↓
Embeddings: HuggingFaceEmbeddings all-MiniLM-L6-v2 (local)                 src/vectorstore.py
   ↓
Vector store: FAISS, saved in data/index (rebuilt when documents change)
   ↓
User query ─→ Query rewriting with memory ("What about carry-forward?" → standalone question)
   ├── Vector search  (FAISS retriever, k=8)                               src/retrieval.py
   └── Keyword search (BM25Retriever, k=8)
   ↓
Hybrid results: EnsembleRetriever (weighted Reciprocal Rank Fusion)
   ↓
Reranking: cross-encoder ms-marco-MiniLM-L-6-v2 → top 4 chunks
   ↓
Relevance guard: best rerank score < -4 → "not found" (the LLM is not called)
   ↓
LLM + memory: ChatPromptTemplate + MessagesPlaceholder | ChatOllama       src/prompts.py, src/llm.py
   ↓
Citation engine + hallucination guard (sentence → source matching, number check)   src/citations.py
   ↓
Grounded answer + sources                                                  src/pipeline.py
   ↓
Streamlit UI                                                               app.py
```

The query-time flow is a **LangGraph state graph** (`src/graph.py`):

```mermaid
graph LR
  START --> rewrite_query --> retrieve --> rerank
  rerank -- relevant chunks --> generate --> verify
  rerank -- nothing relevant --> not_found
  verify -- grounded --> save_turn
  verify -- unsupported / NOT_FOUND --> not_found --> save_turn --> END
```

- **State** (`RagState`) holds the question, the rewritten query, candidates, reranked documents, the answer,
  citations, groundedness and warnings.
- **Routing:** conditional edges after `rerank` and `verify` decide between answering and "not found".
- **Memory:** LangGraph's `MemorySaver` checkpointer keeps the `messages` of each chat session, keyed by
  `thread_id`. **Clear conversation** in the UI starts a new thread. The last 6 turns go into the prompts.
- **Monitoring:** `RagAssistant.ask` streams node updates and records the latency of each stage. The UI and the
  evaluation report show it.

## 2. How each requirement is met

| Requirement (project brief) | Implementation |
|---|---|
| 1. Load documents from a local folder, ≥ 2 formats, chunking, embeddings, local vector DB | 4 formats via LangChain loaders; `RecursiveCharacterTextSplitter`; `HuggingFaceEmbeddings`; FAISS |
| 2. Basic semantic retrieval | FAISS `as_retriever()` |
| 3. Hybrid search (vector + BM25, combined) | `BM25Retriever` + FAISS retriever in `EnsembleRetriever` (RRF) |
| 4. Reranking: Query → Retrieval → Candidates → Reranking → Final context → LLM | `retrieve` and `rerank` graph nodes; cross-encoder as a LangChain `BaseDocumentCompressor` |
| 5. Conversational memory ("What about carry-forward?") | LangGraph checkpointer memory + query rewriting node |
| 6. Source citations, grounded answers | Citation engine cites only files that support an answer sentence |
| 7. Streamlit UI: chat, history, clear/reset, sources, error messages | `app.py` |
| 8. Hallucination handling, clear "not found" | 3 guards: relevance threshold, `NOT_FOUND` instruction, post-answer grounding check |

## 3. Course concepts used

| Course module | Where it is used |
|---|---|
| M1 – APIs vs local models (OpenAI vs Ollama) | `src/llm.py`: Ollama by default, OpenAI/Gemini optional with a key |
| M1 – Responsible AI | Grounded answers only, visible sources, "not found" instead of guessing, data stays on the machine (section 7) |
| M3 – LangChain, working with LLMs, prompt engineering | `ChatPromptTemplate`, `MessagesPlaceholder`, system rules, temperature 0 |
| M4 – Structured output (Pydantic) | `RagAnswer`, `Passage`, `CitationReport` Pydantic models are the app's response contract |
| M4 – Chains / Runnables (LCEL) | `prompt \| llm \| StrOutputParser()` chains for rewriting and answering |
| M4 – Memory in LangChain | Chat history as LangChain messages, stored by the LangGraph checkpointer |
| M4 W2 – Loaders, chunking, embeddings, vector stores | `PyPDFLoader`, `Docx2txtLoader`, `TextLoader`, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, FAISS |
| M4 W2 – Contextual compression | Reranker implemented as a LangChain document compressor |
| M5 – Loader/splitter, retrievers, memory and RAG chains, Streamlit UI | `src/` modules and `app.py` |
| M5 W3 – Query rewriting | `rewrite_query` node, with a keyword check against topic drift |
| M5 W3 – Hybrid retrievers and BM25 | `BM25Retriever` + `EnsembleRetriever` |
| M5 W3 – Two-stage retrieval and cross-encoder re-ranking | `retrieve` → `rerank` nodes |
| M5 W4 – Distiller, citation engine, hallucination guard | Reranker filter as distiller; `src/citations.py` |
| M5 W4 – Latency and evaluation monitoring | Per-stage latency in the UI and `scripts/evaluate.py` |
| M5 W5–6 – LangGraph (state, nodes, conditional edges, checkpointer) | `src/graph.py` |
| M7 W2 – RAG evaluation with RAGAS | `scripts/evaluate.py --ragas` (faithfulness, context recall) |

**Considered but not used:**
- **HyDE / multi-query:** each adds an extra LLM call per question. Hybrid search already finds the right
  document for 100% of the golden questions.
- **Pinecone, AWS, Docker:** the brief asks for a local solution with no paid or complex infrastructure.
- **MCP, agents, Graph RAG, vectorless RAG:** these fit Project 3 or other use cases better than this one.

## 4. Approach and design decisions
- **Hybrid search:** vector search finds paraphrases ("carrying over" ≈ "carry-forward"). BM25 finds exact terms
  ("VPN", "INR 9,000"). Rank fusion combines them without normalizing their different score scales.
- **Cross-encoder reranking:** the reranker reads the question and the passage together, so it is more precise
  than embedding similarity. It runs only on about 12 candidates, so it is fast. Its score is also used to decide
  "is anything relevant at all?".
- **Hallucination mitigation in layers:**
  1. **Before the LLM:** if the best chunk scores below the threshold, the app answers "not found" and does not
     call the LLM.
  2. **In the prompt:** answer only from the context, otherwise output `NOT_FOUND`. Temperature is 0.
  3. **After the LLM (citation engine):** each answer sentence is matched to the most similar sentence in the
     retrieved chunks. Only chunks that support a sentence are cited. If no sentence is supported, the answer is
     replaced with "not found". Numbers in the answer that are not in the sources produce a visible warning.
- **Why the citation check is code, not the LLM:** a small local model (3B) is unreliable at judging its own
  answers or filling structured citation fields. In testing it listed every file as a source and approved wrong
  answers. Embedding matching is deterministic and fast (~0.1 s).
- **Query rewriting guard:** small models sometimes drift to an earlier topic ("And sick leave?" became a
  notice-period question). The rewrite must keep the new keywords of the question, otherwise the original
  question is used.

## 5. Project structure
```
enterprise-rag/
├── app.py                         Streamlit UI
├── start.ps1                      One-click start (starts Ollama, then the UI)
├── requirements.txt
├── .env.example                   Optional settings (LLM provider, API keys, thresholds)
├── src/
│   ├── config.py                  All settings (overridable through environment variables)
│   ├── loaders.py                 LangChain document loaders
│   ├── chunking.py                Text splitter
│   ├── vectorstore.py             Embeddings + FAISS index (persisted, auto-rebuilt)
│   ├── retrieval.py               BM25 + FAISS hybrid (EnsembleRetriever), cross-encoder reranker
│   ├── prompts.py                 Prompt templates
│   ├── llm.py                     LLM provider selection (Ollama / OpenAI / Gemini)
│   ├── citations.py               Citation engine + hallucination guard
│   ├── graph.py                   LangGraph workflow, routing, memory
│   └── pipeline.py                RagAssistant entry point, Pydantic response models, latency
├── data/
│   ├── docs/                      SAMPLE INPUT: 7 company documents in 4 formats
│   └── eval/golden_set.json       17 evaluation questions with expected sources and answers
├── scripts/
│   ├── generate_sample_docs.py    Recreates the sample documents
│   ├── run_demo.py                Scripted conversations → sample_output/demo_transcript.md
│   └── evaluate.py                Evaluation (+ optional RAGAS) → sample_output/evaluation_report.md
├── sample_output/                 SAMPLE OUTPUT: demo transcript, evaluation report
└── tests/                         pytest: pipeline, citation guard, headless UI test
```

## 6. Setup (Windows, about 10 minutes)
Prerequisites: **Python 3.10+** and **Ollama** (https://ollama.com, free).
```powershell
cd enterprise-rag
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
ollama pull llama3.2:3b                 # local LLM, about 2 GB
```
The embedding and reranker models (~100 MB) download automatically on the first run. After that the app works
offline.

Optional: copy `.env.example` to `.env` and set `OPENAI_API_KEY` or `GOOGLE_API_KEY` to use a cloud LLM.

## 7. Run
```powershell
.\start.ps1                                       # or: .\.venv\Scripts\python -m streamlit run app.py
```
Open http://localhost:8501. The first start builds the index (about 30 seconds).

| Command | Purpose |
|---|---|
| `.\.venv\Scripts\python scripts\run_demo.py` | Scripted multi-turn demo, writes `sample_output/demo_transcript.md` |
| `.\.venv\Scripts\python scripts\evaluate.py` | Evaluation on 17 golden questions, writes `sample_output/evaluation_report.md` |
| `.\.venv\Scripts\python scripts\evaluate.py --ragas` | Same, plus RAGAS metrics (slow on a local LLM: 20–40 min) |
| `.\.venv\Scripts\python -m pytest -q` | Automated tests (Ollama must be running) |

**Your own documents:** put `.pdf`, `.docx`, `.txt` or `.md` files into `data/docs/` and click
**Re-index documents** in the sidebar.

## 8. Sample input and output
- **Input:** `data/docs/` (7 documents) and `data/eval/golden_set.json` (17 questions, including 1 follow-up and
  3 out-of-scope questions).
- **Output:** `sample_output/demo_transcript.md` (real conversations with sources) and
  `sample_output/evaluation_report.md` / `evaluation_results.json` (metrics).

Evaluation results (local llama3.2:3b, 17 golden questions):

| Retrieval hit | Citation accuracy | Answer accuracy | "Not found" accuracy | RAGAS faithfulness | RAGAS context recall | Avg latency |
|---|---|---|---|---|---|---|
| 100% | 100% | 100% | 100% | 0.92 | 0.81 | 1.1 s |

Example from the transcript:
```
User: What is the leave policy?            → answer from Leave_Policy.pdf
User: What about carry-forward?            → rewritten to a carry-forward question; "maximum of 10 unused days..."
User: And sick leave?                      → "12 days of paid sick leave per year..."
User: Who won the cricket world cup?       → "I could not find this information..." (no sources)
```

## 9. Responsible AI
- **Grounding and transparency:** every answer shows its sources and the exact passages. Answers that can't be
  matched to a source are blocked or flagged.
- **No guessing:** out-of-scope questions get a clear "not found" with a pointer to HR.
- **Privacy:** documents, embeddings and the LLM stay on the local machine by default. Nothing is sent to an
  external service unless an API key is configured.
- **Limits:** this is a demo on fictional documents. Answers should be checked against the official policy before
  important decisions.

## 10. Limitations
- A 3B local model is fast on a laptop but writes less fluently than cloud models. Set an API key for better
  wording.
- The thresholds (`MIN_RERANK_SCORE`, `SUPPORT_MIN_SCORE`, `CITATION_MIN_SIMILARITY`) are tuned on the sample
  documents and may need adjusting for other documents.
- Memory lives in the app process (`MemorySaver`). Restarting the app clears all conversations.
- RAGAS scores from a small local judge model are noisy. Use an API model as judge for reliable numbers.

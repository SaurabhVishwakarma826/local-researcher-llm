# Local AI Research Assistant

A fully local research assistant that answers questions about your own PDFs, with citations, memory, tools and image understanding. It runs on a **CPU laptop** with [Ollama](https://ollama.com) and **Qwen2.5**. No cloud APIs, no data leaves the machine.

It's also a **learning project**: every feature was built step by step, measured against an evaluation set, and kept or reverted based on the numbers. This README records what was built **and what was learned**, including the mistakes.

---

## What it does

- **Chat with your PDFs:** answers only from your documents, cites sources as `[1]`, and says "I don't know" when the answer isn't there.
- **Hybrid retrieval:** dense embeddings + BM25 keyword search, fused with RRF, then reranked by a cross-encoder.
- **Memory:** remembers the recent conversation, and durable facts about you across sessions, with commands to view, add and forget them.
- **Follow-up questions:** "and what about the starting value?" is searched correctly.
- **Tools and workflows:** calculator, date arithmetic, document search, and a sandboxed Python tool, run through a LangGraph workflow.
- **Reads images:** transcribes scanned pages and describes figures with a vision model, so their content becomes searchable.
- **Safety checks in code:** flags numbers that no tool or document produced, flags citations that don't support their sentence, and blocks sensitive data (ID, card, account, phone numbers, passwords) from being saved to memory.
- **Evaluation harness:** golden question set, retrieval and answer metrics, an agent eval, a scripted multi-turn chat eval, and run-to-run comparison.

## Tech stack

| Part | Choice |
|---|---|
| LLM | `qwen2.5:7b` via Ollama (`qwen2.5:3b` for faster experiments) |
| Vision model | `qwen2.5vl:3b` |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector store | Chroma (persistent, local) |
| Keyword search | BM25 |
| PDF parsing | PyMuPDF |
| OCR (audit) | RapidOCR |
| Orchestration | LangGraph (workflow), hand-built ReAct loop (agent) |
| Language | Python 3.11+ |

Tested on Windows 11, Intel Core Ultra 7, 32 GB RAM, CPU only.

---

## Quick start

```bash
# 1. Install Ollama, then pull the models
ollama pull qwen2.5:7b
ollama pull qwen2.5vl:3b      # only needed for scanned pages and figures

# 2. Python environment
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt

# 3. Put your PDFs in data/pdfs/  (this folder is git-ignored)

# 4. Chat
python chat.py --docs          # memory + answers from your PDFs
python chat.py                 # plain chat with memory
```

Chat commands: `/memory`, `/remember TEXT`, `/forget N`, `/forget all`, `/reset`, `/stats`, `/quit`.

The first run indexes your PDFs. With vision ingestion on, each scanned page or figure takes about 1–2 minutes on CPU, once: every vision result is cached in `data/vision_cache/`.

### Other entry points

```bash
python -m app.rag "What is the RDF substitution target?"     # one-shot RAG answer
python -m app.workflow "How many days until 1 April 2027?"   # LangGraph tool workflow
python -m app.agent "your question" --python                 # ReAct agent (+ sandboxed Python)
python eval/run_eval.py retrieval --label my_run             # retrieval metrics
python eval/run_eval.py answer --label my_run                # end-to-end answer metrics
python eval/run_eval.py compare run_a run_b                  # compare two runs
```

---

## Project structure

```
local-researcher/
├── app/
│   ├── config.py          # every tunable setting, each with the measurement behind it
│   ├── llm.py             # the ONLY file that talks to Ollama (text, tools, images)
│   ├── tokens.py          # exact token counting with the model's own tokenizer
│   ├── embed.py           # embeddings (refuses text longer than the model's limit)
│   ├── ingest.py          # PDF -> clean pages (tables, headers/footers, scans, figures)
│   ├── vision_ingest.py   # vision model: transcribe scans, describe figures (cached, audited)
│   ├── chunk.py           # pages -> structure-aware chunks; figures get their own chunks
│   ├── store.py           # Chroma store, re-indexes when files OR the pipeline change
│   ├── retrieve.py        # dense / BM25 / hybrid + RRF, cross-encoder reranking
│   ├── rag.py             # question -> retrieve -> prompt -> cited answer
│   ├── prompt.py          # strips fake control tokens from untrusted text
│   ├── tools.py           # tool registry: calculator, dates, search, (opt-in) Python
│   ├── sandbox.py         # layered sandbox for model-written Python
│   ├── agent.py           # hand-built ReAct loop with safeguards
│   ├── workflow.py        # LangGraph workflow: router -> retrieve -> dates -> math -> answer
│   ├── memory.py          # short-term memory strategies (trim / window / summary / facts)
│   ├── longterm.py        # long-term memory on disk, never-store filter, corrections, forgetting
│   ├── rewrite.py         # follow-up search: concat, model rewrite, union
│   └── citecheck.py       # flags citations that don't support their sentence
├── chat.py                # the assistant (CLI)
├── eval/
│   ├── golden.jsonl       # 52 questions: answerable, unanswerable, near-miss, false premise...
│   ├── check_golden.py    # verifies every evidence phrase really exists in the PDFs
│   ├── run_eval.py        # retrieval / answer / rescore / compare
│   ├── agent_eval.py      # 11 multi-step tool cases
│   └── results/           # saved runs (JSON)
├── Experiments/           # 01–25: one script per learning experiment (see below)
└── data/                  # GIT-IGNORED: pdfs/, chroma/, memory/, vision_cache/, private/
```

---

## Results at a glance

| What | Before | After | What changed |
|---|---|---|---|
| Retrieval hit@3 | 0.85 (dense) | **0.94** | BM25 hybrid + RRF + MiniLM reranker |
| Answerable questions correct | 0.61 (3B) | **0.85** | 7B model, same prompt and retrieval |
| Refused correctly (unanswerable) | 1.00 | **1.00** | kept throughout |
| Contradictory answers | 9 | **0** | 7B + worked-example prompt |
| Multi-step tool tasks | 4/11 (agent, 3B) | **10/11** | fixed workflow (LangGraph) + 7B |
| Memory recall at turn 20 | 0/4 (trim/window) | **4/4** | fact extraction |
| Follow-up search | 15/20 (raw) | **20/20** | union of raw + joined queries |
| Multi-turn chat with docs | 4/11 | **9/11** | v3 prompt, statement routing, union search |
| Figure questions retrieve the figure | impossible | **4/4** | vision ingestion |

All numbers come from this repo's evaluation scripts, at temperature 0 with a fixed seed.

---

## The phases and what I learned

### Phase 1: LLM fundamentals
Raw Ollama API, tokenization, sampling, chat templates, a streaming CLI chatbot.
- **Prefill ~66 tok/s vs decode ~10–13 tok/s** (3B, CPU): reading is cheap, writing is expensive.
- **`num_ctx` truncates silently.** In chats, Ollama keeps the system message and drops the oldest messages.
- **Temperature 0 makes answers repeatable, not correct.**
- A plain-text "injection" instruction inside user content worked completely on the 3B model.

### Phase 2: Tokens and embeddings
- English ≈ 5.6 characters per token; number tables ≈ 1.1, so tables cost **~5× more** per page.
- Embeddings blur exact details: negation scored 0.84 similarity, `NH44` vs `NH48` 0.93.
- The embedding model **silently truncated** text past 512 tokens.

### Phase 3: RAG pipeline
Ingestion → chunking → store → cited answers.
- Most early bugs were in **ingestion**, not the model: lost table captions, duplicated cells, a two-column resume misread as a table.
- An **index version** in the fingerprint forces re-indexing when the pipeline changes, not just when files do.

### Phase 4: Evaluation
A 52-question golden set (8 dev / 44 test) with retrieval and answer metrics.
- **No score threshold could separate answerable from unanswerable questions**: 8 of 11 near-misses scored like real ones.
- The dev set was always perfect; the test set exposed the real failures.
- **Read the answers:** several "failures" were checker bugs.

### Phase 5: Better retrieval
- Hybrid search and a reranker took **hit@3 from 0.85 to 0.94**. A bigger reranker was 8× slower for the same score.
- Once retrieval was good, **the bottleneck moved to generation.**

### Phase 6: Tools, agents and workflows
- Single tool calls: **10/12** correct choices. Multi-step agent tasks: **1/8**.
- After a tool failed, the small model **quietly computed numbers itself, wrongly**, so a code check now flags any number no tool or document produced.
- A free agent → a **fixed workflow** (LangGraph) took multi-step tasks from 4/11 to 7/11; **7B** made it 10/11. Structure fixed planning failures; model size fixed reading failures.
- A **7B model on the same RAG prompt** lifted answerable accuracy 0.61 → 0.85.
- Sandboxed Python (AST allowlist, separate process, timeout, output cap, human approval). **A sandbox protects the machine, not your data**: a data-leak injection needs no dangerous tool at all.

### Phase 7: Memory
- A rewritten summary was unreliable with 3B (3/3, then 0/4 on almost the same conversation). **Append-only fact extraction: 4/4.**
- Long-term memory: storing **your exact words** beat model-extracted facts (4/5 vs 3/5). Rewriting gives the model chances to damage your data.
- Sensitive data is blocked by **code**, not the model's judgement. Every memory outcome is shown, including "nothing saved".
- Follow-ups: **union search** (raw + joined queries) scored 20/20. Joining alone failed questions that switch topic.
- Chat with docs: **4/11 → 9/11** through four measured changes. A code **citation checker** had 0/25 false alarms on known-good citations.

### Phase 8: Multimodal
- Images cost **one token per 28 × 28 px**, with a floor of ~1,050 tokens. A page image costs 2.3–5× its text. Repeat questions on the same image are ~16× cheaper thanks to prompt caching.
- **OCR vs vision model:** equal accuracy on text both read, but OCR **silently dropped ~15%** of photographed pages (7 s/page vs 120 s/page).
- **Always render what the user sees:** extracting the raw image fed OCR a sideways page.
- An audit found **4 of 12 figure descriptions with real errors**, including an invented threshold. Fixed with structured output (the model classifies, code decides) and an OCR cross-check on every number.

### Lessons that held across every phase
1. **Measure before believing**, including your own explanations.
2. **Change one thing at a time**, and make the tools warn you when you don't.
3. **A test only measures what it contains.** Several "perfect" scores fell apart on the first case they didn't include.
4. **Separate retrieval failures from generation failures** before fixing anything.
5. **Code checks beat model promises.**
6. **Give small models small, structured jobs.**
7. **Fluent output isn't correct output.**
8. **Use the system yourself.** Live use found problems no scripted test did.

---

## Experiments

| # | Script | Topic |
|---|---|---|
| 01–05 | `01_raw_api` … `05_sampling` | Ollama API, prefill/decode speed, threads, `num_ctx`, sampling |
| 06–07 | `06_templates`, `07_prompting` | Chat templates, roles, injection, few-shot, JSON output |
| 08–09 | `08_tokens`, `09_embeddings` | Tokenization, exact counting, embedding failures |
| 10–13 | `10_ingest` … `13_rag` | PDF inspection, chunking, retrieval, RAG prompt versions |
| 15–17 | `15_tools`, `16_agent`, `17_python_tool` | Tool calling, agent safeguards, sandbox + injection |
| 18–22 | `18_memory` … `22_citecheck` | Memory strategies, long-term memory, follow-ups, chat eval, citation checker |
| 23–25 | `23_vision`, `24_ocr`, `25_multimodal` | Image token cost, OCR vs VLM, multimodal RAG |

---

## Configuration

Everything tunable lives in `app/config.py`, and each value carries a comment with the measurement that chose it. Key settings:

| Setting | Value | Why |
|---|---|---|
| `LLM_MODEL` | `qwen2.5:7b` | 0.85 vs 0.61 answerable; ~2× slower than 3B |
| `RETRIEVAL_MODE` / `RERANKER` | `hybrid` / `minilm` | hit@3 0.94 |
| `RAG_PROMPT_STYLE` / `CHAT_DOC_STYLE` | `v3` | worked example: 0 contradictions with 7B |
| `FOLLOWUP_QUERY` / `UNION_K` | `union` / 4 | 20/20 on follow-up search |
| `LONGTERM_DESIGN` | `verbatim` | 4/5 vs 3/5 |
| `VISION_INGEST` | `True` | scans and figures become searchable |
| `INDEX_VERSION` | 4 | bump whenever ingestion or chunking changes |

---

## Known limitations

- **Speed:** with 7B on CPU, a chat turn with documents takes 30–45 s. A GPU removes most of this.
- **Small test sets:** 2 PDFs, 44 test questions, 11 chat turns. Results hold for this corpus, not every corpus.
- **Pronouns after a topic change** ("what does *it* say…") can be read as the previous topic; the assistant refuses instead of asking.
- **The model sometimes cites a document for something you told it**; the citation checker flags it.
- **Figure descriptions can misread words**, especially non-English text. Only numbers are cross-checked.
- **The memory file is plain text** on disk (git-ignored, not encrypted).
- **The Python sandbox is not a security boundary** (no memory limit on Windows). Real isolation needs a container.

## Roadmap

- [ ] Phase 9: fine-tuning (LoRA / QLoRA) on an RTX 4060 Ti
- [ ] Phase 10: FastAPI backend + Streamlit UI
- [ ] Phase 11: Docker deployment (also: proper sandbox isolation)

---

## Privacy

`data/` is **git-ignored** and must stay that way: it holds your PDFs, the vector store, the memory file and cached vision outputs. Never commit personal documents. Check before every push:

```bash
git status --ignored
```

Suggested `.gitignore`:

```
venv/
__pycache__/
data/
eval/results/*.json
*.pyc
.env
```

## Acknowledgements

Built as a self-directed, 12-phase learning project on running and evaluating LLM systems locally.
Models: [Qwen2.5](https://github.com/QwenLM/Qwen2.5), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5), [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2).

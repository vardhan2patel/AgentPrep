# AI Interview Preparation Agent

A multi-agent LangGraph workflow that turns a job description + your resume
into a tailored interview preparation report: role-fit analysis, architecture
concepts to review, and practice questions. Includes a FAISS + OpenAI
embeddings RAG pipeline for follow-up Q&A over your resume PDF, and optional
LangSmith tracing for observability into the agent chain.

## How it works

```
analyze_input -> classify_project --(router)--> ai_architect          \
                                   --(router)--> web_architect          -> generate_questions -> compile_report
                                   --(router)--> enterprise_architect  /
```

**5 specialized nodes:**
1. `analyze_input` — synthesizes the JD and resume into short summaries, flags skill gaps
2. `classify_project` — router node: classifies the role as `ai_based`, `web_based`, or `enterprise_based`
3. `architect` (conditionally routed) — one of three specialized architect agents runs based on step 2's output, each focused on different concepts (agent orchestration & RAG for AI roles; API/DB/deployment for web roles; integration & governance for enterprise roles)
4. `generate_questions` — produces tailored technical + behavioral interview questions
5. `compile_report` — assembles everything into the final report (pure formatting, no LLM call)

**Conditional routing** is implemented with `graph.add_conditional_edges()` in
`agent/graph.py` — only one of the three architect nodes actually executes
per run, chosen dynamically based on the classifier's output.

**RAG pipeline** (`agent/rag.py`): resume PDF → chunked with
`RecursiveCharacterTextSplitter` → embedded with OpenAI embeddings → stored
in a local FAISS index → top-k similarity search grounds each follow-up
answer.

**LangSmith tracing**: set `LANGCHAIN_API_KEY` in `.env` and every LLM call
and node execution is automatically traced — viewable at smith.langchain.com.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env` and add an LLM key — you only need **one** of these:

- **Groq (free, no credit card)** — get a key at https://console.groq.com/keys, set `GROQ_API_KEY`
- **OpenAI (paid, requires billing)** — get a key at https://platform.openai.com/api-keys, set `OPENAI_API_KEY`

If both are set, Groq is used automatically. Note: the PDF follow-up Q&A
feature specifically requires `OPENAI_API_KEY`, since it needs OpenAI's
embeddings model (Groq doesn't offer embeddings) — everything else works
fully on the free Groq tier.

## Usage

**Interactive (default)** — prompts you to paste the job description, then
opens a native file picker to select your resume PDF:
```bash
python main.py
```

**Dry run** — no API key or prompts needed, exercises the full graph with a
fake LLM to verify the wiring works:
```bash
python main.py --dry-run
```

**Non-interactive** — pass files directly, useful for repeated testing:
```bash
python main.py --jd path/to/jd.txt --resume-pdf path/to/resume.pdf
```

After the report prints, you'll be asked if you want to do follow-up Q&A
over your resume PDF (requires `OPENAI_API_KEY`).

**Demo UI (optional):** a thin Streamlit wrapper is included purely for
screen-recording a demo/GIF — it calls the exact same `agent/graph.py` as
the CLI, no core logic duplicated:
```bash
streamlit run streamlit_app.py
```

## Project structure

```
interview-prep-agent/
├── main.py              # CLI entry point (interactive prompts + file picker)
├── agent/
│   ├── state.py          # shared graph state schema
│   ├── config.py         # env vars (Groq/OpenAI/LangSmith)
│   ├── llm.py             # LLM factory (Groq, OpenAI, or fake for dry-run)
│   ├── nodes.py           # the 5 node functions + router logic
│   ├── graph.py           # LangGraph wiring with conditional edges
│   └── rag.py             # PDF text extraction + FAISS/OpenAI embeddings Q&A
├── requirements.txt
└── .env.example
```

## Requests per run

A normal run makes 4 LLM calls: `analyze_input`, `classify_project`, one
architect variant (only one of three runs), and `generate_questions`.
`compile_report` does no LLM call — it just formats the report. Follow-up
PDF Q&A adds one OpenAI embeddings call plus one chat call per question asked.

## Notes on scope / next steps

- Currently a CLI tool; a natural extension is wrapping `agent/graph.py` in
  a small FastAPI app for a web front end.
- The fake LLM in `agent/llm.py` (used by `--dry-run`) cycles through fixed
  canned responses purely to prove the graph wiring works without an API
  key — not for realistic output.
- Skill gap detection, question generation, etc. are single-pass LLM calls;
  a deeper version could add self-critique/revision loops as extra graph
  nodes.

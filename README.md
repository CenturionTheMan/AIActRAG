[![AI Act Assistant](https://img.shields.io/badge/AI%20Act%20Assistant-Live%20demo-blue)](https://aiact.michaldziedziak.com)



# Introduction

[![](.github/readme_img/demo_ask.gif?raw=true)](https://aiact.michaldziedziak.com)

The AIActRAG project is a web application that answers questions about the
[EU AI Act](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02024R1689-20260727)
(Regulation (EU) 2024/1689).
It is built on Retrieval-Augmented Generation (RAG) - instead of relying on what a language model
remembers about the law, the application first searches the official text of the Act
and then asks the model to answer using only the passages it found.

The project has three main goals:

- turn the consolidated text of the Act from EUR-Lex into a structured, searchable database
- build a retriever that finds the right articles for a question, and measure how well it does it
- show the answer together with the passages it relies on, so the user can check it in the source

The retrieval pipeline combines:

- dense search with the [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) embedding model
  ([sqlite-vec](https://github.com/asg017/sqlite-vec))
- sparse BM25 search (SQLite FTS5)
- reciprocal rank fusion of both result lists (hybrid search)
- reranking with the [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) cross-encoder

The answer is written by Google Gemini (free tier).
The application is not legal advice - the answer may be incomplete or wrong.

# Project structure

```
AIActRAG/
├── backend/
│   ├── ingest/
│   │   ├── download_ai_act.py      # Downloads the Act from EUR-Lex and converts it to XML
│   │   └── build_db.py             # Splits the XML into chunks, embeds them, builds the database
│   ├── rag/
│   │   ├── retriever.py            # Dense, BM25, hybrid and reranked search
│   │   └── generator.py            # Gemini calls: follow-up rewriting and answer generation
│   ├── api/
│   │   └── main.py                 # FastAPI server: question endpoint, daily limits, serves the frontend
│   └── evaluations/                # Jupyter notebooks with retriever evaluations
├── data/
│   ├── xml/                        # The Act converted to structured XML
│   ├── ai_act.db                   # SQLite database with chunks, vector index and full-text index
│   └── eval_questions.csv          # Evaluation questions with reference answers and relevant articles
├── frontend/                       # Svelte web interface
├── Dockerfile
└── Makefile
```

# How the RAG works

```mermaid
flowchart LR
    A[EUR-Lex HTML] --> B[download_ai_act.py] --> C[XML] --> D[build_db.py] --> E[(ai_act.db)]
    Q[Question] --> R{Follow-up?}
    R -- yes --> W[Gemini: rewrite to<br/>standalone question] --> S
    R -- no --> S[Dense + BM25 search]
    E --> S
    S --> F[RRF fusion<br/>top 80] --> X[Cross-encoder<br/>rerank, top 5] --> G[Gemini: answer<br/>from sections] --> U[Answer + sources]
```

### Preparing the data

The consolidated text of the Act (with all amendments) is downloaded from EUR-Lex.
The HTML is parsed into a structured XML document, keeping the hierarchy of the law:
chapters, sections, articles, paragraphs, points and annexes.
Cross-references (for example "referred to in Article 6(2)") are detected and resolved to element ids.

### Chunking

The database is built from the XML in the following way:

- every article and annex is a **section** - a whole section is what the language model gets as context
- every paragraph (or annex part) is a **chunk** - a chunk is what gets embedded and searched
- every chunk starts with a header containing its path in the Act
  (`EU AI Act > Chapter II - PROHIBITED AI PRACTICES > Article 5 - Prohibited AI practices`)
  and the lead-in sentence of its list, so a single point still carries its context
- chunks longer than 512 tokens are cut into overlapping windows (50 tokens of overlap)
- references such as "Chapter V" are expanded with the chapter title ("Chapter V (GENERAL-PURPOSE AI MODELS)"),
  so a passage that only cites a chapter by number still matches questions about its topic

The result is 767 chunks in 133 sections, stored in a single SQLite file
with a vector index (cosine distance) and a full-text index (BM25).

### Retrieval

For every question, the retriever:

1. finds the 50 closest chunks by embedding similarity (dense search)
2. finds the 50 best chunks by BM25 (sparse search)
3. merges both lists with reciprocal rank fusion - ranks are fused instead of raw scores,
   because cosine similarity and BM25 scores are not comparable
4. rescores the top 80 fused chunks with a cross-encoder, which reads the question and the chunk together
5. keeps the top 5 chunks and replaces them with their whole sections (duplicates are removed)

### Generation

The sections are sent to Gemini with an instruction to answer only from them,
cite the articles it relies on and say so when the sections do not contain the answer.

Follow-up questions such as "Are there any exceptions to that?" cannot be searched on their own.
Before retrieval, Gemini rewrites them into a standalone question using the conversation history.

Free-tier Gemini models are often overloaded, so the generator tries a chain of models
and moves on to the next one when a model is unavailable, rate-limited or too slow.
The user sees every step of this process in real time.

# Evaluation

The retriever was evaluated on a set of 203 questions written for this project,
each with a reference answer and the articles needed to answer it
(see [data/eval_questions.csv](data/eval_questions.csv)).
The questions cover many types - definitions, prohibitions, obligations, deadlines, numeric values,
amended provisions and multi-hop questions that need more than one article.
Questions without an answer in the Act and questions answered only by recitals were left out,
which leaves 196 questions, split into a dev set (145) and a test set (51).

A question counts as a **hit@k** when all of its required articles are among the sections of the top k chunks.

### Comparison of retrieval methods (bge-small-en-v1.5)

![](.github/readme_img/eval_hit_at_k.png?raw=true)

| Method   | Dev hit@3 | Dev hit@5 | Dev hit@10 | Test hit@3 | Test hit@5 | Test hit@10 |
|----------|-----------|-----------|------------|------------|------------|-------------|
| dense    | 84.1%     | 86.9%     | 91.7%      | 76.5%      | 78.4%      | 84.3%       |
| bm25     | 80.7%     | 85.5%     | 91.0%      | 82.4%      | 84.3%      | 86.3%       |
| hybrid   | 89.0%     | 90.3%     | 95.2%      | 80.4%      | 86.3%      | 90.2%       |
| reranked | **93.1%** | **94.5%** | **97.9%**  | **88.2%**  | **90.2%**  | **92.2%**   |

Dense and BM25 search fail on different questions, so combining them gives a clear gain.
Reranking adds another few percentage points and is the method used by the application.
The gain is largest on easy and hard questions:

![](.github/readme_img/eval_difficulty.png?raw=true)

<details>
<summary>Hit@5 by question type</summary>

![](.github/readme_img/eval_question_type.png?raw=true)

</details>

### Larger embedding model

For comparison, dense search alone was also tested with the much larger
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) model
(on a slightly older version of the question set, 193 questions):

| Method                     | Dev hit@5 | Test hit@5 | Time per question (CPU) |
|----------------------------|-----------|------------|-------------------------|
| Qwen3-Embedding-0.6B dense | 92.4%     | 93.9%      | ~1.2 s                  |
| bge-small dense            | 86.9%     | 78.4%      | ~0.01 s                 |
| bge-small reranked         | 94.5%     | 90.2%      | ~0.6 s                  |

Qwen3 is a strong retriever on its own, but it is about 20 times larger and much slower on a CPU.
The small model with hybrid search and reranking reaches similar results
and fits a cheap server without a GPU, so it was chosen for the application.

The notebooks with all results, charts and the list of missed questions are in
[backend/evaluations](backend/evaluations).

# User guide

### Installation

To run the project, the user needs Python 3.12, Node.js and a
[Gemini API key](https://aistudio.google.com/apikey) (the free tier is enough).
The key is stored in a `.env` file in the root folder:

```
Gemini_API_Key=your_key
```

The dependencies can be installed with the following commands:

```bash
git clone https://github.com/CenturionTheMan/AIActRAG.git
cd AIActRAG
python -m venv .venv
make install
```

### Running the application

The database (`data/ai_act.db`) is included in the repository, so the application can be started right away.
For development, the API and the frontend are started in two terminals:

```bash
make api            # FastAPI on http://localhost:8000
make dev-frontend   # Vite dev server, forwards questions to the API
```

The whole application can also be run as a single Docker image, available on http://localhost:8000:

```bash
make docker
```

### Rebuilding the data

To download the latest version of the Act and build the database again:

```bash
make download                                     # EUR-Lex -> data/xml
make db                                           # data/xml -> data/ai_act.db
make db ARGS="--model Qwen/Qwen3-Embedding-0.6B"  # with a different embedding model
```

The embedding model is saved in the database, so the retriever always uses the same model for questions.

### Limits

The public demo uses the free tier of Gemini, so every user can ask 10 questions per day,
and all users share a pool of 450 questions per day. Both limits reset at midnight Pacific time
and are defined at the top of `backend/api/main.py`.

# License

The project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

The text of the AI Act comes from [EUR-Lex](https://eur-lex.europa.eu), (c) European Union.
Only the Official Journal of the European Union is authentic.

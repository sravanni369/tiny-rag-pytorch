# PROJECT PROMPT — tiny-rag-pytorch

Build a small, runnable PyTorch project that makes today's inputs usable by anyone:
the RAG cheat-sheet pipeline (screenshots), the 9 storytelling frameworks post, and
"The Agent Decision" book (AI AGENTS.pdf) as live demo corpora.

## The idea
The RAG cheat sheet's retrieval half — load, chunk, embed, store, retrieve — rebuilt
with ZERO heavy dependencies: no LangChain, no vector DB, no downloaded model.
Pure PyTorch TF-IDF embeddings + cosine similarity. "The R in RAG, in ~150 lines."

## Deliverables (repo: github.com/sravanni369/tiny-rag-pytorch, public, code-only)
1. `rag_lite/retriever.py` — tokenizer, word-overlap chunker, TF-IDF vectorizer
   built on torch tensors, cosine top-k search. Docstrings, type hints.
2. `data/frameworks.json` — the 9 storytelling frameworks (name / what it is /
   when to use / action step), summarized in original words, credited.
3. `demo_frameworks.py` — CLI: describe your situation, get the right framework
   (semantic recommendation over the 9).
4. `demo_book.py` — CLI: point at ANY .pdf/.txt (e.g. The Agent Decision) + ask a
   question, get the top-k most relevant passages. The book itself is NOT
   committed — users bring their own document.
5. README: what/why, architecture (load -> chunk -> embed -> retrieve), REAL
   demo output pasted from actual runs, honest limitations (lexical TF-IDF, not
   neural embeddings — and why that's fine at this scale).

## Rules
- Everything must run as committed (python demo_*.py works cold).
- Real outputs only in README; no invented benchmarks.
- PyTorch used for the actual math (tensor ops, matmul, topk) — this doubles as
  the ladder's "PyTorch tensor drills" + "mini RAG chunker" + "embeddings
  similarity" rungs in one project.
- Push to GitHub with gh (already authenticated as sravanni369).

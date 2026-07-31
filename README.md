# tiny-rag-pytorch

The **R in RAG, in ~150 lines of pure PyTorch.** No LangChain, no vector database,
no API keys, no model downloads — just `load -> chunk -> embed -> retrieve` built
from tensor ops you can read in one sitting.

```
Documents -> chunk_text() -> TF-IDF tensors -> cosine matmul -> top-k passages
```

## Why

Every RAG cheat sheet shows the same pipeline: loader, splitter, embeddings, vector
store, retriever. This repo implements that retrieval half with zero heavy
dependencies so you can see exactly what a "vector store" does: it's a normalized
matrix, and search is one `matrix @ query` followed by `torch.topk`.

At the scale of one book or one knowledge base, IDF-weighted lexical retrieval is
fast, transparent, and a strong baseline — and when it misses, you can see *why*
(see Limitations).

## Files

| File | What it does |
|---|---|
| `rag_lite/retriever.py` | Tokenizer, overlapping word-window chunker, TF-IDF vectorizer on torch tensors, cosine top-k search |
| `rag_lite/ollama_embed.py` | Same interface, neural embeddings via a local Ollama model (`nomic-embed-text`) |
| `compare_embedders.py` | Runs both backends over the same queries so you can see where each breaks |
| `demo_frameworks.py` | "Which storytelling framework fits my situation?" — semantic recommender over 9 classic communication frameworks |
| `demo_book.py` | Ask questions against **any** local `.pdf`/`.txt` and get the most relevant passages |
| `data/frameworks.json` | The 9 frameworks (Golden Circle, Minto Pyramid, ABT, …) with when-to-use and action steps |

## Quickstart

```bash
pip install torch pymupdf   # pymupdf only needed for PDF input
python demo_frameworks.py "I have one shot to pitch the board tomorrow"
python demo_book.py --doc your_book.pdf "when should I buy instead of build an agent"
```

## Real output (unedited)

```
$ python demo_frameworks.py "I have one shot to pitch the board tomorrow"

1. ABT: And, But, Therefore (Randy Olson)  (match 0.291)
   What: Shared context, a problem, then your solution - in exactly three beats.
   Do this: Write the ask as one sentence using and, but, therefore.

2. The StoryBrand Framework (Donald Miller)  (match 0.120)
3. Minto's Pyramid Principle (Barbara Minto)  (match 0.098)
```

```
$ python demo_book.py --doc "AI AGENTS.pdf" "when should I buy instead of build an agent" -k 2

Indexed 627 chunks from AI AGENTS.pdf
--- passage 1 (chunk 309, score 0.218) ---
...Use the five walls as the no-code-vs-code tripwire, and the honest team test:
will someone still be maintaining this in eighteen months? If not, lean buy or
no-code. Teams choose wrong for predictable reasons - hype, resume-building,
"we have engineers," and sunk cost...
```

(Book demo shown against *The Agent Decision* by Woongsik Su — bring your own
document; no book text is included in this repo.)

## How it works

1. **Chunk** — overlapping word windows (default 120 words, 30 overlap), so
   sentences straddling a boundary stay retrievable from both sides.
2. **Embed** — term-frequency vectors weighted by smoothed IDF
   (`log((1+N)/(1+df)) + 1`, same formula scikit-learn uses), L2-normalized.
3. **Store** — one dense `torch.Tensor` of shape `(n_chunks, vocab)`.
4. **Retrieve** — `scores = matrix @ query_vec` is cosine similarity (both sides
   normalized); `torch.topk` returns the passages.

## Two backends: lexical and neural

`TfidfRetriever` is the default — zero setup, no downloads. `OllamaRetriever`
is a drop-in with the identical `.search()` interface, backed by a local
embedding model. Still fully offline, still no API key.

```bash
ollama pull nomic-embed-text
python demo_frameworks.py --neural "we shipped late, time for the postmortem"
python demo_book.py --doc your_book.pdf --neural "when should I buy instead of build"
python compare_embedders.py        # head-to-head on the same corpus
```

### Measured difference (unedited output of `compare_embedders.py`)

| Query | TF-IDF picks | Neural picks |
|---|---|---|
| "our project failed and I need to run the postmortem" | StoryBrand ❌ (0.208) | **What, So What, Now What** ✅ (0.582) |
| "I have one shot to pitch the board tomorrow" | ABT ✅ (0.291) | ABT ✅ (0.539) |
| "I need my team to carry the message themselves" | StoryBrand ✅ (0.447) | StoryBrand ✅ (0.611) |
| "how do I open a status update for busy executives" | 3-Act ❌ (0.204) | ABT ~ (0.475) |

The first row is the whole argument for neural embeddings: "postmortem" and
"debrief" share no letters, so TF-IDF cannot connect them and picks a framework
that merely reuses more words. The embedding model connects them on meaning.

The last row is the honest counterweight — the ideal answer there is Minto's
Pyramid ("lead with the answer... senior audiences want the decision first").
Neural ranks it #2 at 0.471, a hair behind ABT; TF-IDF doesn't surface it in the
top 3 at all. Better, not solved.

## Limitations (honest ones)

- **TF-IDF is lexical.** Synonyms don't match — that's the postmortem row above.
  Use `--neural` when recall matters more than setup cost.
- **Neural costs an embedding call per chunk at index time.** Fine for a book
  (627 chunks, a couple of minutes on CPU); plan differently for a corpus.
- Dense matrix either way — fine for thousands of chunks, wasteful for millions.
- Retrieval-only: it finds passages, it doesn't write answers. Feed the passages
  to any LLM for the "G" in RAG.

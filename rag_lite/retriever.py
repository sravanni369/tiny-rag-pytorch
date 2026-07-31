"""A minimal retrieval engine built on plain PyTorch tensors.

Implements the retrieval half of the classic RAG pipeline —
load -> chunk -> embed -> store -> retrieve — with no vector database,
no external embedding model and no framework. Documents are embedded
as L2-normalised TF-IDF vectors held in a single torch matrix, and
retrieval is one cosine-similarity matmul + topk.

This is intentionally lexical (word overlap, IDF-weighted). At the
scale of "one book" or "nine frameworks" it is fast, transparent and
surprisingly hard to beat — and every step is inspectable.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split text into alphanumeric word tokens."""
    return _TOKEN_RE.findall(text.lower())


def chunk_text(text: str, chunk_words: int = 120, overlap: int = 30) -> list[str]:
    """Split text into overlapping word-window chunks.

    Overlap keeps sentences that straddle a boundary retrievable from
    both sides — the same reason LangChain's splitters default to a
    non-zero chunk_overlap.
    """
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_words - overlap)
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + chunk_words]
        if len(window) < 20 and chunks:  # tail too small to stand alone
            break
        chunks.append(" ".join(window))
    return chunks


@dataclass
class SearchHit:
    """One retrieval result: the chunk, its index and cosine score."""

    text: str
    index: int
    score: float


class TfidfRetriever:
    """TF-IDF vector store + cosine search, all torch ops.

    Usage:
        r = TfidfRetriever(chunks)
        hits = r.search("what is an ai agent", k=3)
    """

    def __init__(self, docs: list[str]):
        if not docs:
            raise ValueError("need at least one document")
        self.docs = docs
        tokenized = [tokenize(d) for d in docs]

        vocab: dict[str, int] = {}
        for toks in tokenized:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        self.vocab = vocab

        n_docs, n_terms = len(docs), len(vocab)
        df = torch.zeros(n_terms)
        tf = torch.zeros((n_docs, n_terms))
        for i, toks in enumerate(tokenized):
            for t in toks:
                tf[i, vocab[t]] += 1.0
            tf[i] /= max(1, len(toks))
            df += (tf[i] > 0).float()

        # Smoothed IDF, as in scikit-learn: log((1+N)/(1+df)) + 1
        self.idf = torch.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        matrix = tf * self.idf
        self.matrix = torch.nn.functional.normalize(matrix, dim=1)

    def embed_query(self, query: str) -> torch.Tensor:
        """TF-IDF embed a query into the store's vocabulary space."""
        vec = torch.zeros(len(self.vocab))
        toks = tokenize(query)
        for t in toks:
            j = self.vocab.get(t)
            if j is not None:
                vec[j] += 1.0
        if toks:
            vec /= len(toks)
        vec *= self.idf
        return torch.nn.functional.normalize(vec, dim=0)

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        """Return the top-k chunks by cosine similarity to the query."""
        q = self.embed_query(query)
        scores = self.matrix @ q  # cosine, since both sides are normalised
        k = min(k, len(self.docs))
        top = torch.topk(scores, k)
        return [
            SearchHit(text=self.docs[i], index=int(i), score=float(s))
            for s, i in zip(top.values, top.indices)
        ]


def load_document(path: str) -> str:
    """Read a .txt or .pdf file into one string (PDF needs pymupdf)."""
    if path.lower().endswith(".pdf"):
        import fitz  # pymupdf

        with fitz.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()

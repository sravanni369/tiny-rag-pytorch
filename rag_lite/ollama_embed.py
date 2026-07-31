"""Neural-embedding retriever backed by a local Ollama model.

Drop-in alternative to `TfidfRetriever` with the same `.search()` interface.
TF-IDF matches words; this matches *meaning*, so a query about a "postmortem"
can find a chunk about a "debrief" even with no shared vocabulary.

Requires Ollama running locally with an embedding model pulled:

    ollama pull nomic-embed-text

Everything still runs offline — the model is on your machine, no API key.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import torch

from .retriever import SearchHit

OLLAMA_URL = "http://127.0.0.1:11434/api/embeddings"
DEFAULT_MODEL = "nomic-embed-text"


def embed(text: str, model: str = DEFAULT_MODEL, url: str = OLLAMA_URL) -> torch.Tensor:
    """Embed one string into an L2-normalised tensor via Ollama."""
    payload = json.dumps({"model": model, "prompt": text}).encode()
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            vec = json.load(resp)["embedding"]
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {url}. Is it running? "
            f"Try: ollama pull {model}"
        ) from exc
    return torch.nn.functional.normalize(torch.tensor(vec, dtype=torch.float32), dim=0)


class OllamaRetriever:
    """Semantic vector store: embed once, then cosine top-k on a torch matrix.

    Usage mirrors TfidfRetriever exactly:
        r = OllamaRetriever(chunks)
        hits = r.search("what is an ai agent", k=3)
    """

    def __init__(self, docs: list[str], model: str = DEFAULT_MODEL,
                 url: str = OLLAMA_URL, progress: bool = False):
        if not docs:
            raise ValueError("need at least one document")
        self.docs = docs
        self.model = model
        self.url = url
        rows = []
        for i, d in enumerate(docs):
            if progress and i % 25 == 0:
                print(f"  embedding {i}/{len(docs)}...", flush=True)
            rows.append(embed(d, model, url))
        self.matrix = torch.stack(rows)

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        """Return the top-k chunks by cosine similarity to the query."""
        q = embed(query, self.model, self.url)
        scores = self.matrix @ q
        k = min(k, len(self.docs))
        top = torch.topk(scores, k)
        return [
            SearchHit(text=self.docs[i], index=int(i), score=float(s))
            for s, i in zip(top.values, top.indices)
        ]

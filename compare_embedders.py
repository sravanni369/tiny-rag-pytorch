"""Head-to-head: lexical TF-IDF vs neural embeddings on the same corpus.

Shows exactly where word-overlap retrieval breaks and semantic retrieval
fixes it. Requires Ollama running with `ollama pull nomic-embed-text`.

    python compare_embedders.py
"""

import json
from pathlib import Path

from rag_lite.ollama_embed import OllamaRetriever
from rag_lite.retriever import TfidfRetriever

QUERIES = [
    "our project failed and I need to run the postmortem",
    "I have one shot to pitch the board tomorrow",
    "I need my team to actually carry the message themselves",
    "how do I open a status update for busy executives",
]


def main() -> None:
    data = json.loads((Path(__file__).parent / "data" / "frameworks.json").read_text(encoding="utf-8"))
    frameworks = data["frameworks"]
    corpus = [f"{f['name']}. {f['what']} {f['when']}" for f in frameworks]

    tfidf = TfidfRetriever(corpus)
    print("Embedding 9 frameworks with nomic-embed-text...")
    neural = OllamaRetriever(corpus)
    print()

    for q in QUERIES:
        print(f'QUERY: "{q}"')
        for label, r in (("TF-IDF ", tfidf), ("neural ", neural)):
            hit = r.search(q, k=1)[0]
            name = frameworks[hit.index]["name"]
            print(f"  {label} -> {name}  ({hit.score:.3f})")
        print()


if __name__ == "__main__":
    main()

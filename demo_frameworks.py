"""Which storytelling framework fits my situation? — semantic recommender.

Matches your described situation against nine classic communication
frameworks. Defaults to TF-IDF (zero setup); pass --neural to use local
Ollama embeddings instead, which handle synonyms far better.

    python demo_frameworks.py "I have one shot to pitch the board tomorrow"
    python demo_frameworks.py --neural "we shipped late, time for the postmortem"
"""

import json
import sys
from pathlib import Path

from rag_lite.retriever import TfidfRetriever


def main() -> None:
    args = sys.argv[1:]
    use_neural = "--neural" in args
    if use_neural:
        args.remove("--neural")
    situation = " ".join(args) or "I need to present a plan to my team"

    data = json.loads((Path(__file__).parent / "data" / "frameworks.json").read_text(encoding="utf-8"))
    frameworks = data["frameworks"]

    corpus = [f"{f['name']}. {f['what']} {f['when']}" for f in frameworks]
    if use_neural:
        from rag_lite.ollama_embed import OllamaRetriever
        retriever = OllamaRetriever(corpus)
    else:
        retriever = TfidfRetriever(corpus)

    print(f'Situation: "{situation}"\n')
    for rank, hit in enumerate(retriever.search(situation, k=3), 1):
        f = frameworks[hit.index]
        print(f"{rank}. {f['name']}  (match {hit.score:.3f})")
        print(f"   What: {f['what']}")
        print(f"   Do this: {f['action']}\n")


if __name__ == "__main__":
    main()

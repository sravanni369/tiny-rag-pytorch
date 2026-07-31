"""Which storytelling framework fits my situation? — semantic recommender.

Embeds nine classic communication frameworks as TF-IDF vectors (pure
PyTorch) and matches your described situation against them.

    python demo_frameworks.py "I have one shot to pitch the board tomorrow"
"""

import json
import sys
from pathlib import Path

from rag_lite.retriever import TfidfRetriever


def main() -> None:
    situation = " ".join(sys.argv[1:]) or "I need to present a plan to my team"
    data = json.loads((Path(__file__).parent / "data" / "frameworks.json").read_text(encoding="utf-8"))
    frameworks = data["frameworks"]

    corpus = [f"{f['name']}. {f['what']} {f['when']}" for f in frameworks]
    retriever = TfidfRetriever(corpus)

    print(f'Situation: "{situation}"\n')
    for rank, hit in enumerate(retriever.search(situation, k=3), 1):
        f = frameworks[hit.index]
        print(f"{rank}. {f['name']}  (match {hit.score:.3f})")
        print(f"   What: {f['what']}")
        print(f"   Do this: {f['action']}\n")


if __name__ == "__main__":
    main()

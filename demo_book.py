"""Ask questions against any local document — retrieval-only RAG.

Loads a .pdf or .txt, chunks it with overlap, embeds every chunk as a
TF-IDF tensor, and returns the passages most relevant to your question.
No API keys, no vector DB, no model downloads.

    python demo_book.py --doc "AI AGENTS.pdf" "when should I buy instead of build?"
"""

import argparse
import textwrap

from rag_lite.retriever import TfidfRetriever, chunk_text, load_document


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrieval-only RAG over one document")
    ap.add_argument("--doc", required=True, help="path to a .pdf or .txt file")
    ap.add_argument("question", nargs="+", help="your question")
    ap.add_argument("-k", type=int, default=3, help="passages to return (default 3)")
    ap.add_argument("--neural", action="store_true",
                    help="use local Ollama embeddings instead of TF-IDF (slower to index, better recall)")
    args = ap.parse_args()

    question = " ".join(args.question)
    text = load_document(args.doc)
    chunks = chunk_text(text, chunk_words=120, overlap=30)
    if args.neural:
        from rag_lite.ollama_embed import OllamaRetriever
        retriever = OllamaRetriever(chunks, progress=True)
    else:
        retriever = TfidfRetriever(chunks)

    print(f"Indexed {len(chunks)} chunks from {args.doc}")
    print(f'Question: "{question}"\n')
    for rank, hit in enumerate(retriever.search(question, k=args.k), 1):
        passage = textwrap.fill(" ".join(hit.text.split()), width=88)
        print(f"--- passage {rank} (chunk {hit.index}, score {hit.score:.3f}) ---")
        print(passage[:700])
        print()


if __name__ == "__main__":
    main()

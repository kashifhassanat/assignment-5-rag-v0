from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from rag import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, DEFAULT_TOP_K, RagIndex, answer_question


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the local document collection a cited question.")
    parser.add_argument("question", nargs="+", help="the question to answer")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="number of chunks used by the answer step")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    documents_dir = Path(os.getenv("RAG_DOCUMENTS_DIR", root / "documents"))
    # This file is generated locally, so it stays out of Git.
    index_path = Path(os.getenv("RAG_INDEX_PATH", root / ".rag" / "index.json"))
    index = RagIndex.load_or_build(documents_dir, index_path, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
    result = answer_question(index, " ".join(args.question), max(1, args.top_k))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

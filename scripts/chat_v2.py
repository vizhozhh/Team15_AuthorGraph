"""Ask one question against the same GraphRAG engine used by Streamlit."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.chat import FocusChat
from research_atlas.slm import LocalOllamaSLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--qwen", action="store_true", help="Use local qwen3.5:4b to rank text evidence")
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--bm25", action="store_true", help="Use lexical retrieval without embedding")
    strategy.add_argument("--hybrid", action="store_true", help="Combine BM25 and embedding with weighted RRF")
    parser.add_argument("--author-id", action="append", default=[], help="Use a resolved author ID instead of a name")
    args = parser.parse_args()
    model = LocalOllamaSLM(model="qwen3.5:4b", timeout=45) if args.qwen else None
    engine = FocusChat(dense_search=not args.bm25, text_rank="hybrid" if args.hybrid else "embedding")
    result = engine.answer(args.question, slm=model, selection={"authors": args.author_id})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

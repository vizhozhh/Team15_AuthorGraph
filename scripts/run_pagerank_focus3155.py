"""Compute and verify Coauthor & Citation PageRank on focus3155."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from research_atlas.common import write_csv, write_json
from research_atlas.pagerank import compute_focus_pagerank
from research_atlas.search_data import FocusCorpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PageRank rankings on focus3155.")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    corpus = FocusCorpus()
    result = compute_focus_pagerank(corpus, top_k=args.top_k)

    if args.verify:
        assert result["coauthor_graph"]["nodes"] == 10866
        assert result["coauthor_graph"]["edges"] == 41630
        assert abs(result["coauthor_graph"]["pagerank_sum"] - 1.0) < 1e-6
        assert result["citation_author_graph"]["internal_paper_citations"] == 2106
        assert abs(result["citation_author_graph"]["pagerank_sum"] - 1.0) < 1e-6

    summary = {k: v for k, v in result.items() if k != "all_rows"}
    write_json(ROOT / "reports/focus3155_pagerank.json", summary)
    write_csv(
        ROOT / "reports/focus3155_author_pagerank.csv",
        sorted(result["all_rows"], key=lambda r: (-r["coauthor_pagerank"], r["author_id"])),
    )

    print(
        f"Coauthor PR: {summary['coauthor_graph']['nodes']} nodes, "
        f"{summary['coauthor_graph']['edges']} edges, sum={summary['coauthor_graph']['pagerank_sum']}"
    )
    print("Top 5 Coauthor PageRank:")
    for i, row in enumerate(summary["top_coauthor_pagerank"][:5], 1):
        print(f"  {i}. {row['name']} | PR={row['coauthor_pagerank']:.6f} | deg={row['coauthor_degree']} | papers={row['papers_in_focus3155']}")

    print(
        f"Citation PR: {summary['citation_author_graph']['nodes']} nodes, "
        f"{summary['citation_author_graph']['edges']} edges, sum={summary['citation_author_graph']['pagerank_sum']}"
    )
    print("Top 5 Citation PageRank:")
    for i, row in enumerate(summary["top_citation_pagerank"][:5], 1):
        print(f"  {i}. {row['name']} | PR={row['citation_pagerank']:.6f} | in_w={row['citation_in_weight']} | papers={row['papers_in_focus3155']}")


if __name__ == "__main__":
    main()

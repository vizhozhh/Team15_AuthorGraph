"""Mechanical source, type and end-to-end retrieval checks. No human labels assumed."""
from pathlib import Path
import sys
import json
from collections import Counter
from hashlib import sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from research_atlas.chat import FocusChat
from research_atlas.aliases import canonical_id
from research_atlas.common import ROOT, read_jsonl, write_json
from research_atlas.evidence_graph import evidence_graphs
from research_atlas.review import tasks,summary
from research_atlas.semantic import load_mentions, STORE
from qwen_semantic import papers


def main():
    chat = FocusChat(dense_search=False)
    docs,focus = papers()
    data = read_jsonl(STORE/"mentions.jsonl")
    for r in data:
        text = docs[r["paper_id"]][r["field"]]
        assert sha256(text.encode()).hexdigest()==r["text_sha256"]
        assert text[r["start"]:r["end"]]==r["name"]
    failures = []
    checks = 0
    withheld = 0
    for row in chat.semantic_rows:
        method,target = row["spans"]
        pid = row["paper_id"]
        link = "trên bộ dữ liệu" if target["kind"]=="Dataset" else "cho bài toán"
        q = f'Bài nào dùng {method["name"]} {link} {target["name"]}?'
        result = chat.answer(q)
        candidates = [g for g in evidence_graphs(result,chat.data) if pid in g.nodes]
        if chat.review_evidence[pid]["ai_status"]!="both_support":
            assert not candidates and pid in result["withheld_ids"]
            withheld += 1
            continue
        if not candidates:
            failures.append(dict(id=pid,question=q))
            continue
        graph = candidates[0]
        left,right = graph.edges
        assert (left["from"],left["to"],right["from"],right["to"])==(pid,canonical_id(method),canonical_id(method),canonical_id(target))
        for edge,span in zip(graph.edges,row["spans"],strict=True):
            proof, = edge["proofs"]
            source, = [r for r in result["sources"] if r["source_ref"]==edge["source_ref"]]
            assert pid==proof["paper_id"]==source["paper_id"]==edge["paper_id"]
            assert source["excerpt"]==proof["text"]==row["quote"] and source["url"]
            assert docs[pid][proof["field"]][proof["match_start"]:proof["match_end"]]==span["name"]
            checks += 1
    info = dict(scope="focus3155",test_type="mechanical round-trip using names from exported edges",
                ner_offsets_checked=len(data), focus_ner_offsets_checked=sum(r["paper_id"] in focus for r in data),
                legacy_offsets_checked=len(load_mentions(chat.data.papers)), pair_questions=len(chat.semantic_rows),
                failures=failures, withheld=withheld, supported=len(chat.semantic_rows)-withheld, verified_hops=checks, relation_counts=Counter(r["relation"] for r in chat.semantic_rows),
                usage_counts=Counter(r["usage"] for r in chat.semantic_rows if "usage" in r))
    print(json.dumps(info,ensure_ascii=False,indent=2))
    write_json(ROOT/"reports/semantic_audit.json",info)
    if not (ROOT/"reports/review_baseline.json").exists():
        write_json(ROOT/"reports/review_baseline.json",summary(tasks(),{}))
    if failures:
        raise SystemExit(1)


if __name__=="__main__":
    main()

"""Live local Ollama smoke verification against installed <=9B model on http://127.0.0.1:11434."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.slm import LOCAL_MODELS, LocalOllamaSLM, SLMError, list_local_ollama_models
from research_graph.storage import write_json

V5_KG = ROOT / "results/research_asia/v5/collab/knowledge_graph.json.gz"
V24_MAN = ROOT / "results/research_asia/v24/graphrag/experiment_evidence_v24/experiment_manifest.json"


def run_smoke(out_path: Path, model: str | None = None) -> dict:
    installed = list_local_ollama_models()
    chosen = model
    if chosen is None:
        chosen = next((cand for cand in LOCAL_MODELS if any(m.startswith(cand) for m in installed)), None)
    if not chosen:
        raise SLMError(f"Không có model hợp lệ trong LOCAL_MODELS trên máy. Đã cài: {installed}")

    slm = LocalOllamaSLM(model=chosen, timeout=90)
    meta = slm.check_available()
    rag = GraphRAG(load_graph(V5_KG), experiment_manifest=V24_MAN)

    queries = [
        ("LOCAL_KG_AUTHORS", "Tác giả nào nổi bật nhất về knowledge graphs?"),
        ("LOCAL_CROSS_TAOBAO", "So sánh kết quả trên Taobao qua các bài báo?"),
    ]
    cases = []
    for cid, q in queries:
        res = rag.answer(q, slm=slm)
        cases.append({
            "id": cid,
            "mode": res.get("mode"),
            "selected_fact_ids": res.get("selected_fact_ids"),
            "supplemented_fact_ids": res.get("supplemented_fact_ids"),
            "usage": res.get("usage"),
            "api_error": res.get("api_error"),
            "answer_prefix": (res.get("answer") or "")[:240],
        })
    report = {
        "installed_ollama_models": installed,
        "selected_model": chosen,
        "model_metadata": meta,
        "cases": cases,
        "passed": sum(1 for c in cases if c["mode"] == "local_slm"),
        "total": len(cases),
    }
    write_json(out_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/research_asia/v25/local_ollama_smoke.json")
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()
    res = run_smoke(args.out, model=args.model)
    print(json.dumps({"selected_model": res["selected_model"], "passed": res["passed"], "total": res["total"], "cases": res["cases"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

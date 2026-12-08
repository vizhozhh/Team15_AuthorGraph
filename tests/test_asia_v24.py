"""Branch C (v24) HTML span-table extraction, cross-paper GraphRAG, Neo4j v7 schema, and standalone Kaggle B2 tests."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from kaggle_qwen35.btl_runner import ASIA_REPAIR_HINT, SCIER_REPAIR_HINT, find_repair_manifest, make_messages
from research_graph.experiment_evidence import (
    ABLATION_OR_ATTACK_ROW_RE,
    PARSER_VERSION,
    _discover_paper_dataset_aliases,
    extract_experiment_events,
    parse_html_experiment_blocks,
)
from research_graph.knowledge import load_graph
from research_graph.neo4j_sync import LABELS, RELATIONS, _validate_graph
from research_graph.rag import GraphRAG, resolve_default_experiment_manifest, validate_claims
from scripts.audit_slm_v22 import PaperBiasedWeakSLM
from scripts.finalize_kaggle_b2 import finalize_b2

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
KG_V7 = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")
V21_MANIFEST = Path("results/research_asia/v21/graphrag/experiment_evidence_v21/experiment_manifest.json")
V24_MANIFEST = Path("results/research_asia/v24/graphrag/experiment_evidence_v24/experiment_manifest.json")


@pytest.fixture(scope="module")
def graphs_and_rags():
    g5 = load_graph(KG_V5)
    g7 = load_graph(KG_V7)
    rag5 = GraphRAG(g5, experiment_manifest=V24_MANIFEST)
    rag7 = GraphRAG(g7, experiment_manifest=V24_MANIFEST)
    return g5, g7, rag5, rag7


def test_v24_html_span_tabular_aliases_and_filters():
    assert PARSER_VERSION == "exp-evidence-v10"

    html_2312 = Path("results/research_asia/v8/experiment_evidence/html_cache/2312.06424.html").read_text(encoding="utf-8")
    blocks = parse_html_experiment_blocks(
        html_2312,
        paper_id="2312.06424",
        source_uri="cached://2312.06424",
        source_sha256="0" * 64,
        arxiv_version="2312.06424v1",
    )
    aliases = _discover_paper_dataset_aliases(blocks)
    assert aliases.get("public") == "Taobao"
    assert aliases.get("industrial") == "Wechat Channels"

    events, _ = extract_experiment_events(blocks, paper_id="2312.06424", arxiv_version="2312.06424v1")
    assert len(events) == 90
    assert {"Taobao", "Wechat Channels"}.issubset({e["dataset_id"] for e in events})
    assert any(
        (e.get("evidence") or [{}])[0].get("dom_id") == "S5.T5"
        and (e.get("evidence") or [{}])[0].get("cell_dom_id", "").startswith("S5.T5.")
        for e in events
    )

    # Top-level span.ltx_tabular is parsed; nested span.ltx_tabular inside <td> is ignored; bare/glued w/o rows rejected.
    assert ABLATION_OR_ATTACK_ROW_RE.search("w/o")
    assert ABLATION_OR_ATTACK_ROW_RE.search("LCN w/ow/o edge")
    synthetic_html = """
    <html><body>
      <figure id="S9.T1" class="ltx_table">
        <figcaption class="ltx_caption">Table 1. Performance on Taobao.</figcaption>
        <span class="ltx_tabular">
          <span class="ltx_thead"><span class="ltx_tr"><span class="ltx_th">Method</span><span class="ltx_th">AUC</span></span></span>
          <span class="ltx_tbody">
            <span class="ltx_tr"><span class="ltx_td">OurModel</span><span class="ltx_td">0.8123</span></span>
            <span class="ltx_tr"><span class="ltx_td">w/o</span><span class="ltx_td">0.7000</span></span>
            <span class="ltx_tr"><span class="ltx_td">LCN w/ow/o edge</span><span class="ltx_td">0.7100</span></span>
          </span>
        </span>
      </figure>
      <figure id="S9.T2" class="ltx_table">
        <figcaption class="ltx_caption">Table 2. ML-1M Comparison.</figcaption>
        <table>
          <thead><tr><th>Model</th><th>HR@10</th></tr></thead>
          <tbody>
            <tr>
              <td><span class="ltx_tabular"><span class="ltx_tr"><span class="ltx_td">BaseNet</span></span></span></td>
              <td>0.6543</td>
            </tr>
          </tbody>
        </table>
      </figure>
    </body></html>
    """
    syn_blocks = parse_html_experiment_blocks(
        synthetic_html,
        paper_id="9999.00001",
        source_uri="memory://syn",
        source_sha256="1" * 64,
        arxiv_version="9999.00001v1",
    )
    tbl_blocks = [b for b in syn_blocks if b["block_type"] == "table"]
    assert len(tbl_blocks) == 2
    syn_events, _ = extract_experiment_events(syn_blocks, paper_id="9999.00001", arxiv_version="9999.00001v1")
    methods = {e["method_id"] for e in syn_events}
    assert "OurModel" in methods
    assert "BaseNet" in methods
    assert "w/o" not in methods
    assert "LCN w/ow/o edge" not in methods


def test_v24_manifest_counts_and_default_preserved(graphs_and_rags):
    g5, _g7, _rag5, rag7 = graphs_and_rags
    assert resolve_default_experiment_manifest(g5, KG_V5) == V21_MANIFEST
    assert len(rag7.all_verified_exp_events) == 2729

    tbl_pids = {e["paper_id"] for e in rag7.all_verified_exp_events if (e.get("evidence") or [{}])[0].get("dom_id")}
    assert len(tbl_pids) == 22
    assert len([e for e in rag7.all_verified_exp_events if e["paper_id"] == "2312.06424"]) == 90

    bad_tokens = [
        e for e in rag7.all_verified_exp_events
        if str(e.get("method_id") or "").startswith("#")
        or len(str(e.get("method_id") or "").strip()) < 2
        or str(e.get("method_id") or "").strip().lower() in {"for", "with", "from", "w/o"}
    ]
    assert bad_tokens == []


def test_v24_cross_paper_qa_scale_note_and_weak_slm_supp(graphs_and_rags):
    _g5, _g7, rag5, rag7 = graphs_and_rags

    r_tb = rag5.answer("So sánh kết quả trên Taobao qua các bài báo?")
    assert r_tb["mode"] == "retrieval_only"
    assert r_tb["query_plan"]["cross_paper"] is True
    auc_row = next(x for x in r_tb["experiment_cross_paper"] if x["dataset"] == "Taobao" and x.get("metric") == "AUC")
    assert auc_row["paper_count"] >= 2
    entry_pids = {e["paper_id"] for e in auc_row["entries"]}
    assert any(p.startswith("2312.06424") for p in entry_pids)
    assert any(p.startswith("2511.12081") for p in entry_pids)
    assert auc_row.get("scale_note") == "khác thang đo (0-1 vs %)"
    assert "khác thang đo (0-1 vs %)" in r_tb["answer"]

    r_ml = rag5.answer("Tổng hợp kết quả thực nghiệm đa bài trên ML-1M theo HR@10?")
    assert r_ml["query_plan"]["cross_paper"] is True
    assert any(x["dataset"] == "ML-1M" and x.get("metric") == "HR@10" and x["comparable_across_papers"] for x in r_ml["experiment_cross_paper"])

    r_sas = rag5.answer("So sánh hiệu năng của SASRec across papers?")
    assert r_sas["matching_papers"] >= 5
    assert any(x.get("comparable_across_papers") is False for x in r_sas["experiment_cross_paper"])

    # Social cs.IR query must stay on category_author_ranking (not hijacked by 'IR' dataset)
    r_ir = rag7.answer("Top tác giả trong cs.IR năm 2024?")
    assert r_ir["query_plan"]["intent"] == "category_author_ranking"
    assert len(r_ir.get("analytics_rows") or []) >= 5

    # Grounding & claim validation + PaperBiasedWeakSLM supplementation
    fb = rag5.fact_bank(r_tb)
    cross_fact = next(f for f in fb if f["kind"] == "experiment_cross_paper")
    valid = validate_claims(
        {"claims": [{"text": cross_fact["text"], "source_ids": cross_fact["source_ids"], "path_ids": cross_fact["path_ids"]}]},
        r_tb,
    )
    assert valid and valid[0]["source_ids"] == cross_fact["source_ids"]
    assert validate_claims(
        {"claims": [{"text": "Giả [S1] https://bad.example", "source_ids": cross_fact["source_ids"], "path_ids": []}]},
        r_tb,
    ) == []

    slm = PaperBiasedWeakSLM()
    r_slm = rag5.answer("So sánh kết quả trên Taobao qua các bài báo?", slm=slm)
    assert r_slm["mode"] == "openrouter_slm"
    selected_kinds = {f["kind"] for f in fb if f["id"] in (r_slm.get("selected_fact_ids") or [])}
    assert "experiment_cross_paper" in selected_kinds
    assert bool(r_slm.get("supplemented_fact_ids"))


def test_v24_streamlit_cross_paper_ui():
    from streamlit.testing.v1 import AppTest

    old_out = os.environ.get("RESEARCH_OUTPUT")
    old_man = os.environ.get("RESEARCH_EXPERIMENT_MANIFEST")
    os.environ["RESEARCH_OUTPUT"] = str(Path("results/research_asia/v5/collab").resolve())
    os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = str(V24_MANIFEST.resolve())
    try:
        at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25)
        at.run()
        assert not at.exception
        q_box = next(ti for ti in at.text_input if "Câu hỏi" in ti.label)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        q_box.set_value("So sánh kết quả trên Taobao qua các bài báo?").run()
        submit_btn.click().run()
        assert not at.exception
        rag_ans = at.session_state["rag_answer"]
        assert rag_ans["query_plan"]["cross_paper"] is True
        assert bool(rag_ans.get("experiment_cross_paper"))
        assert any("Bảng tổng hợp thực nghiệm chéo nhiều bài báo" in m.value for m in at.markdown)
    finally:
        if old_out is None:
            os.environ.pop("RESEARCH_OUTPUT", None)
        else:
            os.environ["RESEARCH_OUTPUT"] = old_out
        if old_man is None:
            os.environ.pop("RESEARCH_EXPERIMENT_MANIFEST", None)
        else:
            os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = old_man


def test_v24_neo4j_openalex_schema_and_validation_artifacts(graphs_and_rags):
    _g5, g7, _rag5, _rag7 = graphs_and_rags
    assert LABELS.get("OpenAlexTopic") == "topicId"
    assert "HAS_OPENALEX_TOPIC" in RELATIONS
    _validate_graph(g7, 1000)

    sync_v7 = json.loads(Path("results/research_asia/v24/neo4j_sync_v7.json").read_text(encoding="utf-8"))
    assert sync_v7["scope"] == "openalex-cs-ir-v7"
    assert sync_v7["nodes"] == 16467
    assert sync_v7["edges"] == 115160
    assert sync_v7["node_counts"]["OpenAlexTopic"] == 16
    assert sync_v7["relation_counts"]["HAS_OPENALEX_TOPIC"] == 152
    assert sync_v7["deleted_nodes_or_edges"] == 0

    val = json.loads(Path("results/research_asia/v24/checks/neo4j_validation.json").read_text(encoding="utf-8"))
    assert val["connected"] is True
    assert val["original_counts_match_csv"] is True
    assert val["original_social_relation_types"] == 14
    assert val["differences"] == {}
    scoped_topics = [n for n in val["node_counts"] if "ScopedOpenAlexTopic" in n["labels"]]
    assert scoped_topics and scoped_topics[0]["count"] == 16
    scoped_rels = [r for r in val["relation_counts"] if r["relation"] == "SCOPED_HAS_OPENALEX_TOPIC"]
    assert scoped_rels and scoped_rels[0]["count"] == 152


def test_v24_kaggle_standalone_b2_bundle_and_finalize_roundtrip(tmp_path):
    bundle = Path("results/research_asia/v24/kaggle_standalone_bundle")
    upload = bundle / "kaggle_dataset_upload"
    input_zip = upload / "btl_qwen35_inputs.zip"
    manifest = upload / "rejected_371_manifest.jsonl"
    assert input_zip.is_file()
    assert manifest.is_file()
    assert (upload / "dataset-metadata.json").is_file()
    assert find_repair_manifest(upload) == manifest

    scier_msgs = make_messages([{"id": "s1", "text": "BERT outperforms LSTM."}], "scier", repair_mode=True)
    asia_msgs = make_messages([{"id": "a1", "fields": {"title": "T", "abstract": "Evaluated on Taobao."}}], "asia", repair_mode=True)
    assert SCIER_REPAIR_HINT.strip() in scier_msgs[0]["content"]
    assert ASIA_REPAIR_HINT.strip() in asia_msgs[0]["content"]

    nb = json.loads((bundle / "BTL_Qwen35_Repair_Standalone.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 8
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"standalone_cell_{idx}")
    cfg_src = "".join(code_cells[0]["source"])
    for expected in [
        'RUN_MODE = "repair"',
        'REPAIR_TAG = "v24-repair"',
        "BATCH_ITEMS = 1",
        "MAX_NEW_TOKENS = 1024",
        "REPAIR_MANIFEST_PATH = None",
        'KAGGLE_INPUT_ROOT = "/kaggle/input"',
    ]:
        assert expected in cfg_src

    audit = json.loads((bundle / "standalone_prep_audit.json").read_text(encoding="utf-8"))
    cpu = audit["cpu_simulation"]
    assert cpu["auto_discovered_inputs"] is True
    assert cpu["auto_discovered_manifest"] is True
    assert cpu["selected_repair_counts"] == {"test": 276, "test_ood": 75, "asia84": 20}
    assert cpu["original_digest_preserved"] is True

    sim_zip = bundle / "cpu_standalone_simulation" / "btl_qwen35_v24-repair_results.zip"
    rep = finalize_b2(repair_zip=sim_zip, input_bundle=input_zip, output_dir=tmp_path / "b2_out")
    assert rep["merge_audit"]["original_digest_preserved"] is True
    assert rep["merge_audit"]["repaired_record_count"] == 3
    assert rep["merge_audit"]["merged_valid_count"] == 1150
    assert (tmp_path / "b2_out" / "b2_final_kaggle_report.md").is_file()

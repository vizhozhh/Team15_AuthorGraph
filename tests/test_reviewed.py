import json
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from research_atlas.chat import FocusChat
from research_atlas.common import sha256
from research_atlas.reviewed import review_status
from research_atlas.evidence_graph import evidence_graphs


def test_support_disagreement_and_rejection():
    chat = FocusChat(dense_search=False)
    assert Counter(x["ai_status"] for x in chat.review_evidence.values()) == dict(
        both_support=160, both_reject=9, disagree=13
    )
    for method, target, label in (
        ("IVAE", "BestBuy", "disagree"),
        ("MammoExpert", "CBIS-DDSM", "both_reject"),
        ("UltraSTF", "LargeST", "both_support"),
    ):
        result = chat.answer(f"Bài nào dùng {method} trên bộ dữ liệu {target}?")
        source = result["sources"][0]
        assert source["review"]["ai_status"] == label
        assert source["review"]["fulltext_url"].startswith("https://")
        if label == "both_support":
            assert result["status"] == "answered" and len(evidence_graphs(result, chat.data)) == 1
        else:
            assert not evidence_graphs(result, chat.data) and result["candidate_count"] == 0
            assert source["paper_id"] in result["withheld_ids"]
            assert result["status"] == "insufficient_evidence"
    assert review_status("support", "uncertain") == "uncertain"
    with pytest.raises(ValueError):
        review_status("support", "approved")


def test_balanced_blind_packets_round2():
    folder = ROOT / "evaluation/second_review"
    manifest = json.loads((folder / "manifest.json").read_text())
    pools = []
    for v in "AB":
        archive = folder / f"evidence_{v}.zip"
        assert sha256(archive) == manifest["hashes"][archive.name]
        with ZipFile(archive) as z:
            rows = [
                json.loads(line)
                for f in z.namelist()
                if f.endswith(".jsonl")
                for line in z.read(f).splitlines()
            ]
        assert len(rows) == len({r["id"] for r in rows}) == 922
        assert Counter(r["task"] for r in rows) == dict(semantic=22, relations=700, identity=100, bridges=100)
        assert all(
            not {"ai_status", "label", "reason", "label_a", "label_b"} & r["evidence"].keys() for r in rows
        )
        pools.append(sorted(json.dumps(r["evidence"], sort_keys=True) for r in rows))
    assert pools[0] == pools[1]


def test_reviewed_streamlit(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RA_CHAT_SESSIONS", str(tmp_path / "ui.json"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    at.radio(key="v2_page").set_value("Hỏi đáp GraphRAG").run()
    at.session_state["v2_answer_mode"] = "Local"       # deterministic router path; the agent needs a live model
    at.chat_input[0].set_value("Bài nào dùng IVAE trên bộ dữ liệu BestBuy?").run()
    assert not at.exception and "Chưa đủ căn cứ" in " ".join(h.value for h in at.html)
    assert "Hai AI chưa thống nhất" in " ".join(x.value for x in at.caption)
    assert any("Session-AU" in x.value for x in at.text)

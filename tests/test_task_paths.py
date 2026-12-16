from pathlib import Path
from unittest.mock import patch
import socket
import sys

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from audit_task_paths import cases, perturb, sweep
from research_atlas.chat import FocusChat
from research_atlas.evidence_graph import evidence_graphs


@pytest.fixture(scope="module")
def chat():
    return FocusChat(dense_search=False)


@pytest.mark.parametrize("dataset", ["paths", "transfer", "variants", "unseen"])
def test_grounded_answers(chat, dataset):
    cases(chat, f"vi_task_{dataset}.json")


def test_inventory(chat):
    assert sweep(chat)["labels"] == 120


def test_broken_links(chat):
    assert len(perturb(chat)) == 14


@pytest.mark.parametrize("edit", ["offset", "endpoint"])
def test_invalid_witness(chat, edit):
    result = chat.answer("Bài toán suy luận trên đồ thị được giải bằng mô hình nào?")
    edge = result["walks"][0]["edges"][1]
    if edit == "endpoint":
        edge["right"] = "semantic:Method:other"
    else:
        edge["proofs"][0]["match_start"] += 1
    with pytest.raises(ValueError):
        evidence_graphs(result, chat.data)


def test_app_walks_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("RA_OFFLINE", "1")
    monkeypatch.setenv("RA_CHAT_SESSIONS", str(tmp_path / "session.json"))
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network")) as connect:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=65).run()
        app.radio(key="v2_page").set_value("Hỏi đáp GraphRAG").run()
        for q, expected in [
            ("Bài toán suy luận trên đồ thị được giải bằng mô hình nào?", "GraphPRM"),
            (
                "Nhóm nghiên cứu về điền khuyết chuỗi thời gian đa biến thuộc trường nào?",
                "The University of Osaka",
            ),
            ("Ai là tác giả của bài trích dẫn nghiên cứu về phát hiện bot mạng xã hội?", "Buyun He"),
            ("Dự báo giao thông dùng kỹ thuật nào ở KDD năm 2024?", "PatchSTG"),
            ("Bài toán nén mô hình tại KDD năm 2018 có kỹ thuật nào?", "Chưa tìm thấy đường dẫn"),
        ]:
            app.chat_input(key="v2_question").set_value(q).run()
            assert not app.exception and any(expected in el.value for el in app.html), q
        connect.assert_not_called()

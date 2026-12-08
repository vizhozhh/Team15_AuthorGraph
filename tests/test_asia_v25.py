"""Tests for v25: Qwen 3.5 local Ollama SLM integration, Trends UX, and multi-turn Chat UX."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

import research_graph.slm as slm_mod
from research_graph.knowledge import load_graph
from research_graph.rag import GraphRAG
from research_graph.slm import DEFAULT_LOCAL_MODEL, LOCAL_MODELS, LocalOllamaSLM, SLMError

KG_V5 = Path("results/research_asia/v5/collab/knowledge_graph.json.gz")
KG_V7 = Path("results/research_asia/v7/openalex/cs_ir/knowledge_graph.json.gz")


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeOllamaSession:
    def __init__(self, installed_models=None, content=None, done_reason="stop", status_code=200):
        self.installed = installed_models if installed_models is not None else ["qwen3.5:9b"]
        self.content = content
        self.done_reason = done_reason
        self.status_code = status_code
        self.posts = []

    def get(self, url, timeout=3, allow_redirects=False):
        assert url.endswith("/api/tags")
        return _FakeResponse({"models": [{"name": m} for m in self.installed]})

    def post(self, url, json=None, timeout=120, allow_redirects=False):
        self.posts.append({"url": url, "json": json, "allow_redirects": allow_redirects})
        content = self.content
        if content is None:
            facts = json_facts(json)
            pick = next((f["id"] for f in facts if f.get("kind") != "paper"), facts[0]["id"] if facts else "F1")
            content = f"<think>reasoning step</think>\n```json\n{{\"fact_ids\": [\"{pick}\"]}}\n```"
        return _FakeResponse(
            {
                "model": (json or {}).get("model", DEFAULT_LOCAL_MODEL),
                "done_reason": self.done_reason,
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 120,
                "eval_count": 18,
            },
            status_code=self.status_code,
        )


def json_facts(body: dict | None) -> list[dict]:
    import json as _json

    if not body:
        return []
    user_msg = next((m["content"] for m in body.get("messages", []) if m.get("role") == "user"), "{}")
    return _json.loads(user_msg).get("facts") or []


def test_v25_ui_format_cleans_latex_without_touching_ids():
    from research_graph.ui_format import clean_rows, clean_value_text

    assert clean_value_text("55.69(1.37)55.69_{(1.37)}") == "55.69(1.37)"
    assert clean_value_text(r"60.64¯(0.12)\underline{60.64}_{(0.12)}") == "60.64(0.12)"
    assert clean_value_text(r"0.6071\mathbf{0.6071}") == "0.6071"
    # arXiv IDs, DOM anchors and plain numbers must never be altered
    for untouched in ("2407.10112v1#S5.T1.2.26.2", "S5.T1#S5.T1.2.42.9", "78.20", "1.1"):
        assert clean_value_text(untouched) == untouched
    mixed = "AutoInt (AUC: 55.69(1.37)55.69_{(1.37)}, 2407.10112v1#S5.T1.2.26.2)"
    assert clean_value_text(mixed) == "AutoInt (AUC: 55.69(1.37), 2407.10112v1#S5.T1.2.26.2)"
    rows = clean_rows([{"name": "Philip S. Yu", "coauthor_pagerank": 0.0019, "author_id": "a1"}])
    assert rows == [{"Tên": "Philip S. Yu", "PageRank đồng tác giả": 0.0019, "Mã tác giả": "a1"}]


def test_v25_local_ollama_models_and_security_guards():
    for required in ("qwen3.5:9b", "qwen3.5:4b", "qwen3.5:2b", "qwen3.5:0.8b", "qwen2.5-coder:7b"):
        assert required in LOCAL_MODELS
        assert 0 < LOCAL_MODELS[required][0] <= 9_000_000_000

    with pytest.raises(SLMError):
        LocalOllamaSLM(model="qwen3.5:27b")
    with pytest.raises(SLMError):
        LocalOllamaSLM(model="qwen3.5:9b", base_url="https://example.com:11434")
    with pytest.raises(SLMError):
        LocalOllamaSLM(model="qwen3.5:9b", base_url="http://192.168.1.5:11434")

    missing_sess = _FakeOllamaSession(installed_models=["qwen2.5-coder:7b"])
    with pytest.raises(SLMError, match="ollama pull qwen3.5:9b"):
        LocalOllamaSLM(model="qwen3.5:9b", session=missing_sess).check_available()


def test_v25_local_ollama_think_strip_length_guard_and_graphrag_mode():
    len_sess = _FakeOllamaSession(done_reason="length", content='{"fact_ids":["F1"]}')
    with pytest.raises(SLMError, match="done_reason=length"):
        LocalOllamaSLM(model="qwen3.5:9b", session=len_sess).complete_json("sys", {"facts": [{"id": "F1"}]})

    sess = _FakeOllamaSession(installed_models=["qwen3.5:9b"])
    client = LocalOllamaSLM(model="qwen3.5:9b", session=sess)
    meta = client.check_available()
    assert meta["local"] is True and meta["free_only"] is True and meta["parameters"] <= 9_000_000_000

    g5 = load_graph(KG_V5)
    rag5 = GraphRAG(g5)
    res = rag5.answer("Tác giả nào nổi bật nhất về knowledge graphs?", slm=client)
    assert res["mode"] == "local_slm"
    assert res["generation"] == "extractive_graph_facts"
    assert res["slm"]["model"] == "qwen3.5:9b"
    assert res["usage"]["usage"]["cost"] == 0
    assert res["usage"]["usage"]["prompt_tokens"] == 120
    assert sess.posts and sess.posts[0]["json"]["think"] is False
    assert sess.posts[0]["json"]["stream"] is False
    assert isinstance(sess.posts[0]["json"]["format"], dict)
    assert sess.posts[0]["allow_redirects"] is False


def test_v25_streamlit_trends_and_multi_turn_local_chat(monkeypatch):
    from streamlit.testing.v1 import AppTest

    class _MockLocalUI:
        def __init__(self, model="qwen3.5:9b", base_url=None, **kwargs):
            self.model = model

        @property
        def configured(self):
            return True

        def metadata(self):
            return {"provider": "Ollama (Local)", "model": self.model, "local": True, "free_only": True}

        def complete_json(self, system, payload, max_tokens=1800, schema=None):
            facts = payload.get("facts") or []
            preferred = [f["id"] for f in facts if f.get("kind") != "paper"][:4] or [f["id"] for f in facts[:2]]
            return {"fact_ids": preferred}, {"model": self.model, "usage": {"cost": 0}, "local": True}

    monkeypatch.setattr(slm_mod, "list_local_ollama_models", lambda **kwargs: ["qwen3.5:9b", "qwen2.5-coder:7b"])
    monkeypatch.setattr(slm_mod, "LocalOllamaSLM", _MockLocalUI)

    old_out = os.environ.get("RESEARCH_OUTPUT")
    old_man = os.environ.get("RESEARCH_EXPERIMENT_MANIFEST")
    os.environ["RESEARCH_OUTPUT"] = str(Path("results/research_asia/v7/openalex/cs_ir").resolve())
    os.environ.pop("RESEARCH_EXPERIMENT_MANIFEST", None)
    try:
        at = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25)
        at.run()
        assert not at.exception

        # Turn 1 via quick prompt chip (with v24 bundle toggled on)
        v24_chk = next(cb for cb in at.checkbox if "bundle HTML v24" in cb.label)
        v24_chk.set_value(True).run()
        assert not at.exception

        chip_btn = next(b for b in at.button if "Taobao đa bài báo" in b.label)
        chip_btn.click().run()
        assert not at.exception
        assert len(at.session_state["chat_history"]) == 1
        assert at.session_state["rag_answer"]["experiment_cross_paper"]
        assert any("Bảng tổng hợp thực nghiệm chéo nhiều bài báo" in m.value for m in at.markdown)

        # Turn 2 via composer with Local Ollama SLM checked
        slm_chk = next(cb for cb in at.checkbox if "API" in cb.label)
        q_box = next(ti for ti in at.text_input if "Câu hỏi" in ti.label)
        submit_btn = next(b for b in at.button if "Phân tích" in b.label)
        slm_chk.set_value(True)
        q_box.set_value("Tác giả nào nổi bật nhất về knowledge graphs?")
        submit_btn.click().run()
        assert not at.exception
        assert len(at.session_state["chat_history"]) == 2
        assert at.session_state["rag_answer"]["mode"] == "local_slm"
        assert "Xếp hạng tác giả" in at.session_state["rag_answer"]["answer"]

        # Clear conversation button resets chat_history and rag_answer
        clr_btn = next(b for b in at.button if "Xoá hội thoại" in b.label)
        clr_btn.click().run()
        assert not at.exception
        assert at.session_state["chat_history"] == []
        assert "rag_answer" not in at.session_state
    finally:
        if old_out is None:
            os.environ.pop("RESEARCH_OUTPUT", None)
        else:
            os.environ["RESEARCH_OUTPUT"] = old_out
        if old_man is not None:
            os.environ["RESEARCH_EXPERIMENT_MANIFEST"] = old_man

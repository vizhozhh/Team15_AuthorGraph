import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_atlas import slm
from research_atlas.slm import OpenRouterSLM, SLMError, is_free_model, selectable_openrouter_models


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.headers = payload, status, {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http")


class FakeSession:
    def __init__(self, catalog, completion=None):
        self.catalog, self.completion, self.posted = catalog, completion, []

    def get(self, url, **kw):
        return FakeResponse({"data": self.catalog})

    def post(self, url, json=None, **kw):
        self.posted.append(json)
        return FakeResponse(self.completion)


def entry(model, prompt, completion):
    return {"id": model, "pricing": {"prompt": prompt, "completion": completion},
            "supported_parameters": ["response_format"]}


def completion(model, content='{"ok": 1}'):
    return {"model": model, "id": "x", "usage": {},
            "choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def test_qwen_9b_is_selectable_and_within_limit():
    assert "qwen/qwen3.5-9b" in selectable_openrouter_models()
    assert not is_free_model("qwen/qwen3.5-9b")
    assert OpenRouterSLM(api_key="k", model="qwen/qwen3.5-9b").metadata()["free_only"] is False


def test_free_models_listed_first():
    models = selectable_openrouter_models()
    assert is_free_model(models[0])


def test_unlisted_model_rejected():
    with pytest.raises(SLMError):
        OpenRouterSLM(api_key="k", model="qwen/qwen3.5-35b-a3b")


def test_paid_model_sends_price_ceiling_and_accepts_dated_served_id():
    session = FakeSession([entry("qwen/qwen3.5-9b", "0.000000085", "0.000000125")],
                          completion("qwen/qwen3.5-9b-20260301"))
    value, meta = OpenRouterSLM(api_key="k", model="qwen/qwen3.5-9b", session=session).complete_json("s", {"q": 1})
    assert value == {"ok": 1}
    body = session.posted[0]
    assert body["provider"]["allow_fallbacks"] is False
    assert body["provider"]["max_price"] == slm.PAID_MAX_PRICE


def test_paid_model_above_ceiling_is_refused():
    session = FakeSession([entry("qwen/qwen3.5-9b", "0.00001", "0.00001")])
    with pytest.raises(SLMError):
        OpenRouterSLM(api_key="k", model="qwen/qwen3.5-9b", session=session).check_available()


def test_free_model_still_requires_zero_price():
    session = FakeSession([entry("liquid/lfm-3-1.7b:free", "0.000001", "0")])
    with pytest.raises(SLMError):
        OpenRouterSLM(api_key="k", model="liquid/lfm-3-1.7b:free", session=session).check_available()


def test_free_model_sends_zero_max_price():
    session = FakeSession([entry("liquid/lfm-3-1.7b:free", "0", "0")], completion("liquid/lfm-3-1.7b"))
    OpenRouterSLM(api_key="k", model="liquid/lfm-3-1.7b:free", session=session).complete_json("s", {})
    assert session.posted[0]["provider"]["max_price"] == {"prompt": 0, "completion": 0}


def test_different_served_model_is_rejected():
    session = FakeSession([entry("qwen/qwen3.5-9b", "0.000000085", "0.000000125")],
                          completion("qwen/qwen3.5-35b-a3b"))
    with pytest.raises(SLMError):
        OpenRouterSLM(api_key="k", model="qwen/qwen3.5-9b", session=session).complete_json("s", {})


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("research_atlas.slm.load_env", lambda *a, **k: None)
    with pytest.raises(SLMError):
        OpenRouterSLM(api_key="", model="qwen/qwen3.5-9b", session=FakeSession([])).complete_json("s", {})

"""Hosted SLM via OpenRouter. No model weights, embeddings or local inference."""
from __future__ import annotations

import json
import os
import re
import time
from urllib.parse import urlparse

import requests

from .common import load_env

# Total parameters, never just active MoE parameters. Unknown models are rejected.
# References are retained for the report and can be audited independently.
MODELS = {
    "liquid/lfm-3-1.7b:free": (1_730_000_000, "https://huggingface.co/LiquidAI/LFM3-1.7B"),
    # Paid (about $0.085/M prompt, $0.125/M completion at the time of writing); only ever used when chosen explicitly.
    "qwen/qwen3.5-9b": (8_953_803_264, "https://huggingface.co/Qwen/Qwen3.5-9B"),
}
DEFAULT_MODEL = "liquid/lfm-3-1.7b:free"
# Hard price ceiling (USD per million tokens) sent as provider.max_price for non-free models.
PAID_MAX_PRICE = {"prompt": 0.25, "completion": 0.40}


def is_free_model(model_id: str) -> bool:
    return model_id.endswith(":free")


def selectable_openrouter_models() -> list[str]:
    """Whitelisted OpenRouter model ids, free ones first."""
    return sorted(MODELS, key=lambda m: (not is_free_model(m), m))

LOCAL_MODELS = {
    "qwen3.5:9b": (8_953_803_264, "https://huggingface.co/Qwen/Qwen3.5-9B"),
    "qwen3.5:4b": (4_660_000_000, "https://huggingface.co/Qwen/Qwen3.5-4B"),
    "qwen3:4b": (4_022_468_096, "https://huggingface.co/Qwen/Qwen3-4B"),
    "qwen3.5:2b": (2_000_000_000, "https://huggingface.co/Qwen/Qwen3.5-2B"),
    "qwen3.5:0.8b": (800_000_000, "https://huggingface.co/Qwen/Qwen3.5-0.8B"),
    "qwen2.5-coder:7b": (7_615_616_512, "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct"),
}
DEFAULT_LOCAL_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def free_catalog(timeout=30):
    """Public catalog; no key or inference call required."""
    try:
        response = requests.get("https://openrouter.ai/api/v1/models", timeout=timeout)
        response.raise_for_status()
        models = response.json().get("data", [])
        return [{"id": m["id"], "name": m.get("name"), "context_length": m.get("context_length"),
                 "supported_parameters": m.get("supported_parameters", [])}
                for m in models if m.get("id", "").endswith(":free")
                and all(float(m.get("pricing", {}).get(k, "inf")) == 0 for k in ("prompt", "completion"))]
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise SLMError("Không đọc được catalog miễn phí OpenRouter.") from exc


class SLMError(RuntimeError):
    pass


class SLMRateLimitError(SLMError):
    pass


class OpenRouterSLM:
    def __init__(self, api_key=None, model=None, base_url=None, timeout=90, session=None):
        load_env()
        self.model = model or os.getenv("SLM_MODEL", DEFAULT_MODEL)
        if self.model not in MODELS or not 0 < MODELS[self.model][0] <= 9_000_000_000:
            raise SLMError("Model chưa được xác minh có tổng số tham số ≤9B. Chọn model trong danh sách MODELS.")
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.base_url = (base_url or os.getenv("SLM_BASE_URL", "https://openrouter.ai/api/v1")).rstrip("/")
        parsed = urlparse(self.base_url)
        if parsed.scheme != "https" or parsed.hostname != "openrouter.ai" or parsed.path != "/api/v1":
            raise SLMError("Endpoint phải là https://openrouter.ai/api/v1 để tránh gửi nhầm API key.")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.supported_parameters = None
        self.reasoning = {}

    @property
    def configured(self):
        return bool(self.api_key.strip())

    def metadata(self):
        count, source = MODELS[self.model]
        return {"provider": "OpenRouter", "model": self.model, "parameters": count,
                "parameter_source": source, "max_parameters": 9_000_000_000,
                "free_only": is_free_model(self.model)}

    def check_available(self):
        try:
            response = self.session.get(self.base_url + "/models", timeout=self.timeout)
            response.raise_for_status()
            models = response.json().get("data", [])
        except (requests.RequestException, ValueError) as exc:
            raise SLMError("Không đọc được danh sách model OpenRouter.") from exc
        selected = next((m for m in models if m.get("id") == self.model), None)
        if selected is None:
            raise SLMError(f"Model {self.model} hiện không khả dụng trên OpenRouter. Không tự chuyển sang model lớn hơn.")
        pricing = selected.get("pricing") or {}
        try:
            prices = {k: float(pricing.get(k, "inf")) for k in ("prompt", "completion")}
        except (ValueError, TypeError):
            prices = {"prompt": float("inf"), "completion": float("inf")}
        if is_free_model(self.model):
            if any(v != 0 for v in prices.values()):
                raise SLMError("Model không còn giá miễn phí. Dừng gọi API, không chuyển sang model trả phí.")
        else:
            # catalog prices are USD per token; the ceiling is USD per million tokens
            if any(prices[k] * 1_000_000 > PAID_MAX_PRICE[k] for k in prices):
                raise SLMError("Giá model trên OpenRouter vượt mức trần đã cấu hình; dừng gọi API.")
        self.supported_parameters = selected.get("supported_parameters", [])
        self.reasoning = selected.get("reasoning", {}) or {}
        return self.metadata()

    def complete_json(self, system, payload, max_tokens=1800, schema=None):
        if not self.configured:
            raise SLMError("Thiếu OPENROUTER_API_KEY trong .env hoặc ô nhập bảo mật của ứng dụng.")
        if self.supported_parameters is None:
            self.check_available()
        body = {"model": self.model, "messages": [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                "temperature": 0.1, "max_tokens": max_tokens, "stream": False,
                "provider": {"allow_fallbacks": False,
                             "max_price": ({"prompt": 0, "completion": 0} if is_free_model(self.model)
                                           else dict(PAID_MAX_PRICE))}}
        if schema is not None and "structured_outputs" in self.supported_parameters:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "graph_evidence_selection", "strict": True, "schema": schema}}
        elif "response_format" in self.supported_parameters:
            body["response_format"] = {"type": "json_object"}
        if "repetition_penalty" in self.supported_parameters:
            body["repetition_penalty"] = 1.1
        if "top_k" in self.supported_parameters:
            body["top_k"] = 50
        if "seed" in self.supported_parameters:
            body["seed"] = 42
        if "reasoning" in self.supported_parameters:
            body["reasoning"] = ({"effort": "minimal", "exclude": True} if self.reasoning.get("mandatory")
                                 else {"effort": "none", "exclude": True})
        headers = {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json",
                   "X-Title": "Academic Research GraphRAG"}
        # Do not log provider error bodies: they can contain request data or credentials.
        for attempt in range(3):
            try:
                r = self.session.post(self.base_url + "/chat/completions", json=body,
                                      headers=headers, timeout=self.timeout, allow_redirects=False)
            except requests.RequestException as exc:
                raise SLMError("Không kết nối được API OpenRouter; yêu cầu chưa hoàn tất.") from exc
            if r.status_code == 429:
                raise SLMRateLimitError("OpenRouter trả HTTP 429: giới hạn lượt gọi/công suất. Giữ cache và tiếp tục sau; không tự chuyển model trả phí.")
            if r.status_code in (502, 503) and attempt < 2:
                try:
                    delay = min(20, max(1, float(r.headers.get("Retry-After", 2 ** attempt))))
                except ValueError:
                    delay = 2 ** attempt
                time.sleep(delay)
                continue
            if r.status_code != 200:
                raise SLMError(f"OpenRouter trả HTTP {r.status_code}; kiểm tra key, credit và khả năng hỗ trợ JSON của model.")
            try:
                result = r.json()
                served_model = result.get("model", self.model)
                base = self.model.removesuffix(":free")
                if served_model != self.model and not re.fullmatch(re.escape(base) + r"(-\d{8})?", served_model):
                    raise SLMError("API phản hồi model khác với model đã chọn; không chấp nhận kết quả.")
                choice = result["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise SLMError(f"Phản hồi model chưa hoàn tất (finish_reason={choice.get('finish_reason')}); "
                                   "không lưu kết quả dở dang.")
                raw_content = choice["message"]["content"]
                if not isinstance(raw_content, str):
                    raise ValueError("Missing text content")
                content = raw_content.strip()
                if content.startswith("```json\n") and content.endswith("```"):
                    content = content[8:-3].strip()
                value = json.loads(content)
                if not isinstance(value, dict):
                    raise ValueError("expected object")
                return value, {"model": result.get("model", self.model), "usage": result.get("usage", {}),
                               "request_id": result.get("id", "")}
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise SLMError("OpenRouter không trả JSON hợp lệ theo hợp đồng ứng dụng.") from exc
        raise SLMError("API tạm thời không khả dụng.")


def _validate_local_ollama_url(base_url: str | None) -> str:
    url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)).rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise SLMError("Endpoint Ollama cục bộ phải dùng http://127.0.0.1 hoặc http://localhost để tránh gửi dữ liệu ra ngoài.")
    return url


def list_local_ollama_models(base_url: str | None = None, timeout: float = 3.0, session=None) -> list[str]:
    """Return model names installed in the local Ollama daemon."""
    url = _validate_local_ollama_url(base_url)
    sess = session or requests.Session()
    try:
        r = sess.get(f"{url}/api/tags", timeout=timeout, allow_redirects=False)
        r.raise_for_status()
        data = r.json()
        return [str(m.get("name")) for m in (data.get("models") or []) if m.get("name")]
    except (requests.RequestException, ValueError, TypeError) as exc:
        raise SLMError("Không kết nối được Ollama cục bộ (hãy chạy `ollama serve`).") from exc


class LocalOllamaSLM:
    """Local quantized SLM (Qwen 3.5 <=9B) via localhost Ollama HTTP API."""

    def __init__(self, model=None, base_url=None, timeout=120, session=None):
        load_env()
        self.model = model or os.getenv("LOCAL_SLM_MODEL", DEFAULT_LOCAL_MODEL)
        if self.model not in LOCAL_MODELS or not 0 < LOCAL_MODELS[self.model][0] <= 9_000_000_000:
            raise SLMError("Model cục bộ chưa được xác minh tổng tham số ≤9B. Chọn model trong danh sách LOCAL_MODELS.")
        self.base_url = _validate_local_ollama_url(base_url)
        self.timeout = timeout
        self.session = session or requests.Session()
        self._verified = False

    @property
    def configured(self) -> bool:
        return True

    def metadata(self) -> dict:
        count, source = LOCAL_MODELS[self.model]
        return {
            "provider": "Ollama (Local)",
            "model": self.model,
            "parameters": count,
            "parameter_source": source,
            "max_parameters": 9_000_000_000,
            "free_only": True,
            "local": True,
        }

    def check_available(self) -> dict:
        installed = list_local_ollama_models(self.base_url, timeout=min(5.0, float(self.timeout)), session=self.session)
        aliases = {self.model, f"{self.model}:latest"}
        matched = any(
            name in aliases or (self.model.endswith(":latest") and name == self.model.removesuffix(":latest"))
            for name in installed
        )
        if not matched:
            raise SLMError(f"Model {self.model} chưa được tải trong Ollama cục bộ. Chạy lệnh: ollama pull {self.model}")
        self._verified = True
        return self.metadata()

    def complete_json(self, system, payload, max_tokens=1800, schema=None):
        if not self._verified:
            self.check_available()
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "stream": False,
            "think": False,
            "format": schema if schema is not None else "json",
            "options": {
                "temperature": 0.1,
                "num_predict": 8192,          # no per-call cap: a long grounded answer must not be cut; 8192 only stops a runaway loop
                "seed": 42,
                "num_ctx": 16384,      # Ollama defaults to 4096 and silently drops the start of longer prompts
            },
        }
        try:
            r = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout, allow_redirects=False)
        except requests.RequestException as exc:
            raise SLMError("Không kết nối được Ollama cục bộ; kiểm tra `ollama serve`.") from exc
        if r.status_code != 200:
            raise SLMError(f"Ollama trả HTTP {r.status_code}; kiểm tra model {self.model} và dịch vụ cục bộ.")
        try:
            result = r.json()
            if result.get("done_reason") == "length":
                raise SLMError("Phản hồi Ollama bị cắt ngọn (done_reason=length); không lưu kết quả dở dang.")
            raw_content = (result.get("message") or {}).get("content")
            if not isinstance(raw_content, str):
                raise ValueError("Missing text content")
            content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.S).strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
            value = json.loads(content)
            if not isinstance(value, dict):
                raise ValueError("expected object")
            return value, {
                "model": result.get("model", self.model),
                "usage": {
                    "prompt_tokens": int(result.get("prompt_eval_count") or 0),
                    "completion_tokens": int(result.get("eval_count") or 0),
                    "cost": 0,
                },
                "local": True,
            }
        except SLMError:
            raise
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise SLMError("Ollama cục bộ không trả JSON hợp lệ theo hợp đồng ứng dụng.") from exc

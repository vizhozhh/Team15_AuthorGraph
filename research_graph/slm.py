"""Hosted SLM via OpenRouter. No model weights, embeddings or local inference."""
from __future__ import annotations

import json
import os
import time
from urllib.parse import urlparse

import requests

from .storage import load_env

# Total parameters, never just active MoE parameters. Unknown models are rejected.
# References are retained for the report and can be audited independently.
MODELS = {
    "liquid/lfm-3-1.7b:free": (1_730_000_000, "https://huggingface.co/LiquidAI/LFM3-1.7B"),
}
DEFAULT_MODEL = "liquid/lfm-3-1.7b:free"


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
                "parameter_source": source, "max_parameters": 9_000_000_000, "free_only": True}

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
            free = all(float(pricing.get(k, "inf")) == 0 for k in ("prompt", "completion"))
        except (ValueError, TypeError):
            free = False
        if not free:
            raise SLMError("Model không còn giá miễn phí. Dừng gọi API, không chuyển sang model trả phí.")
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
                "provider": {"allow_fallbacks": False, "max_price": {"prompt": 0, "completion": 0}}}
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
                if served_model not in (self.model, self.model.removesuffix(":free")):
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

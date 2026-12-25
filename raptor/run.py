"""One-shot prompt execution against a managed llama-server (`raptor run`).

Builds an OpenAI-compatible chat payload, posts it to the local server and
returns the answer text (reasoning folded/stripped unless --think).
"""
from __future__ import annotations

import base64
import json
import mimetypes
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Built from parts so the reasoning tags never appear literally in this source.
_T_OPEN = "<" + "think" + ">"
_T_CLOSE = "<" + "/" + "think" + ">"
THINK_RE = re.compile(re.escape(_T_OPEN) + r".*?" + re.escape(_T_CLOSE), re.S | re.I)


def strip_think(text: str) -> str:
    """Remove complete reasoning blocks (and any preamble before a stray closing tag)."""
    if not text:
        return ""
    out = THINK_RE.sub("", text)
    if _T_CLOSE in out.lower():
        # the opening tag was consumed by the template: keep what follows the last closing tag
        idx = out.lower().rfind(_T_CLOSE)
        out = out[idx + len(_T_CLOSE):]
    if _T_OPEN in out.lower():
        # unterminated reasoning block (e.g. truncated by max_tokens): drop it
        idx = out.lower().find(_T_OPEN)
        out = out[:idx]
    return out.strip()


def image_data_uri(path: str | Path) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(str(p))[0] or "image/png"
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def build_payload(prompt: str | None = None, messages: list[dict[str, Any]] | None = None,
                  system: str | None = None, max_tokens: int = 512, temperature: float = 0.7,
                  think: bool = False, images: list[str] | None = None, model: str = "local",
                  extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a /v1/chat/completions body. `think=True` keeps reasoning enabled."""
    msgs: list[dict[str, Any]] = []
    if messages:
        msgs.extend(messages)
    else:
        if system:
            msgs.append({"role": "system", "content": system})
        if images:
            content: Any = [{"type": "text", "text": prompt or ""}]
            for img in images:
                content.append({"type": "image_url", "image_url": {"url": image_data_uri(img)}})
            msgs.append({"role": "user", "content": content})
        else:
            msgs.append({"role": "user", "content": prompt or ""})
    payload: dict[str, Any] = {
        "model": model, "messages": msgs, "max_tokens": int(max_tokens),
        "temperature": float(temperature), "stream": False,
    }
    if not think:
        # honoured by Qwen3-style templates; ignored by templates without thinking
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if extra:
        payload.update(extra)
    return payload


def _error_text(e: urllib.error.HTTPError) -> str:
    try:
        raw = e.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return f"HTTP {e.code}"
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err)
            if err:
                return str(err)
            if data.get("message"):
                return str(data["message"])
    except ValueError:
        pass
    return raw[:300] or f"HTTP {e.code}"


def post_chat(url_base: str, payload: dict[str, Any], api_key: str | None = None,
              timeout: float = 600.0) -> dict[str, Any]:
    """POST to {url_base}/v1/chat/completions and normalise the answer."""
    url = url_base.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise RuntimeError(_error_text(e)) from None
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"cannot reach {url}: {e}") from None
    try:
        resp = json.loads(raw)
    except ValueError:
        raise RuntimeError("server answered with non-JSON: " + raw[:200]) from None
    if not isinstance(resp, dict):
        raise RuntimeError("unexpected server response")
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if isinstance(content, list):  # some templates return content parts
        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    think_off = "enable_thinking" in (payload.get("chat_template_kwargs") or {}) and not payload["chat_template_kwargs"]["enable_thinking"]
    cleaned = strip_think(content) if think_off else content.strip()
    return {"ok": True, "content": cleaned, "raw_content": content, "reasoning": reasoning,
            "finish_reason": choice.get("finish_reason"), "usage": resp.get("usage") or {},
            "timings": resp.get("timings") or {}, "model": resp.get("model") or payload.get("model"),
            "response": resp}

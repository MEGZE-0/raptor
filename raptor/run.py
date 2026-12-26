"""One-shot prompt execution against a managed llama-server (`raptor run`).

Builds an OpenAI-compatible chat payload, posts it to the local server and
returns the answer text (reasoning folded/stripped unless --think).
"""
from __future__ import annotations

import ast
import base64
import json
import mimetypes
import re
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable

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


# ---------------------------------------------------------------- modes & verification

MODES = ("chat", "code", "reason")
VERIFY_MODES = ("none", "code", "json", "self-consistency")

MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "chat": {"temperature": None, "system": None},
    "code": {
        "temperature": 0.15,
        "system": "You are an expert software engineer. Return concise, correct, production-ready code first with minimal prose.",
    },
    "reason": {
        "temperature": 0.3,
        "system": "Think step by step, verify each intermediate step carefully, and then state the final answer clearly.",
    },
}

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.S)


def apply_mode(mode: str = "chat", system: str | None = None,
               temperature: float | None = None) -> tuple[str | None, float]:
    """Resolve effective (system_prompt, temperature) for chat/code/reason mode."""
    m = (mode or "chat").strip().lower()
    spec = MODE_DEFAULTS.get(m, MODE_DEFAULTS["chat"])
    if temperature is not None:
        eff_temp = float(temperature)
    elif spec["temperature"] is not None:
        eff_temp = float(spec["temperature"])
    else:
        eff_temp = 0.7
    guide = spec["system"]
    if guide and system:
        eff_sys: str | None = f"{guide}\n\n{system.strip()}"
    elif guide:
        eff_sys = guide
    else:
        eff_sys = system
    return eff_sys, eff_temp


def _strip_code_fence(text: str) -> str:
    t = (text or "").strip()
    m = _FENCE_RE.search(t)
    if m and (t.startswith("```") or len(m.group(0)) >= len(t) * 0.6):
        return m.group(2).strip()
    return t


def verify_json(text: str) -> tuple[bool, Any, str | None]:
    """Validate that `text` (or its outer fenced block) parses as JSON."""
    raw = _strip_code_fence(text)
    if not raw:
        return False, None, "empty JSON output"
    try:
        return True, json.loads(raw), None
    except ValueError as e:
        return False, None, str(e)


def verify_python_code(text: str) -> tuple[bool, str | None]:
    """Check Python AST syntax for fenced python blocks (or raw Python text when no fences exist)."""
    t = (text or "").strip()
    if not t:
        return False, "empty output"
    blocks = _FENCE_RE.findall(t)
    if blocks:
        py_blocks = [(lang.lower(), code) for lang, code in blocks
                     if lang.lower() in ("python", "py", "python3", "")]
        if not py_blocks:
            return True, None
        for lang, code in py_blocks:
            # Skip untagged blocks that are clearly JSON/data rather than Python
            if not lang and code.lstrip().startswith("{"):
                continue
            try:
                ast.parse(code)
            except SyntaxError as e:
                return False, f"SyntaxError at line {e.lineno}: {e.msg}"
        return True, None
    # No fenced blocks: check if the response itself looks like Python code
    if re.search(r"(?m)^\s*(?:def |class |import |from \S+ import )", t):
        try:
            ast.parse(t)
        except SyntaxError as e:
            return False, f"SyntaxError at line {e.lineno}: {e.msg}"
    return True, None


def _norm_consensus(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip().lower())
    return t[:240]


def pick_self_consistency(candidates: list[str], prompt: str = "") -> tuple[str, dict[str, Any]]:
    """Pick the consensus / highest-scored answer from multiple candidate completions."""
    non_empty = [c.strip() for c in candidates if (c or "").strip()]
    if not non_empty:
        return "", {"candidates": len(candidates), "consensus_votes": 0, "scores": []}
    try:
        from .learn import score_answer
        scores = [float(score_answer(c, prompt).get("score") or 0.0) for c in non_empty]
    except Exception:  # noqa: BLE001
        scores = [float(len(c)) for c in non_empty]
    counts = Counter(_norm_consensus(c) for c in non_empty)
    best_idx = max(range(len(non_empty)),
                   key=lambda i: (counts[_norm_consensus(non_empty[i])], scores[i]))
    return non_empty[best_idx], {
        "candidates": len(non_empty),
        "consensus_votes": counts[_norm_consensus(non_empty[best_idx])],
        "scores": scores,
    }


def run_with_verify(chat_fn: Callable[[dict[str, Any]], dict[str, Any]],
                    prompt: str | None = None, *, system: str | None = None,
                    max_tokens: int = 512, temperature: float | None = None,
                    mode: str = "chat", verify: str = "none", think: bool = False,
                    images: list[str] | None = None, model: str = "local",
                    samples: int = 3) -> dict[str, Any]:
    """Execute chat_fn with mode defaults and optional post-generation verification."""
    eff_sys, eff_temp = apply_mode(mode, system, temperature)
    v_mode = (verify or "none").strip().lower()

    if v_mode == "self-consistency":
        n_samples = max(2, int(samples))
        sample_temp = max(eff_temp, 0.4)
        resps: list[dict[str, Any]] = []
        texts: list[str] = []
        for _ in range(n_samples):
            p = build_payload(prompt, system=eff_sys, max_tokens=max_tokens,
                              temperature=sample_temp, think=think, images=images, model=model)
            r = chat_fn(p)
            resps.append(r)
            texts.append(r.get("content") or r.get("reasoning") or "")
        best_text, info = pick_self_consistency(texts, prompt or "")
        chosen = next((r for r in resps if (r.get("content") or r.get("reasoning") or "").strip() == best_text), resps[0])
        chosen = dict(chosen)
        chosen["verify"] = {"mode": "self-consistency", "ok": bool(best_text), **info}
        return chosen

    payload = build_payload(prompt, system=eff_sys, max_tokens=max_tokens,
                            temperature=eff_temp, think=think, images=images, model=model)
    res = dict(chat_fn(payload))
    text = res.get("content") or res.get("reasoning") or ""

    if v_mode == "json":
        ok, _, err = verify_json(text)
        if not ok:
            repair_prompt = (f"Your previous output was not valid JSON ({err}). "
                             f"Return ONLY valid JSON matching the original request:\n{prompt or ''}\n\n"
                             f"Previous output:\n{text}")
            repair_payload = build_payload(repair_prompt, system=eff_sys, max_tokens=max_tokens,
                                           temperature=0.1, think=think, model=model)
            rep = dict(chat_fn(repair_payload))
            rep_text = rep.get("content") or rep.get("reasoning") or ""
            ok2, _, err2 = verify_json(rep_text)
            if ok2 or rep_text.strip():
                res = rep
                res["verify"] = {
                    "mode": "json", "ok": ok2, "repaired": True, "error": err2,
                    "initial_output": text, "initial_error": err,
                }
                return res
            res["verify"] = {
                "mode": "json", "ok": ok, "repaired": False, "error": err,
                "initial_output": text, "initial_error": err,
            }
        else:
            res["verify"] = {"mode": "json", "ok": True, "repaired": False, "error": None}
    elif v_mode == "code":
        ok, err = verify_python_code(text)
        if not ok:
            repair_prompt = (f"Your previous Python code has a syntax error ({err}). "
                             f"Fix the syntax error and return valid Python code for:\n{prompt or ''}\n\n"
                             f"Previous output:\n{text}")
            repair_payload = build_payload(repair_prompt, system=eff_sys, max_tokens=max_tokens,
                                           temperature=0.1, think=think, model=model)
            rep = dict(chat_fn(repair_payload))
            rep_text = rep.get("content") or rep.get("reasoning") or ""
            ok2, err2 = verify_python_code(rep_text)
            if ok2 or rep_text.strip():
                res = rep
                res["verify"] = {
                    "mode": "code", "ok": ok2, "repaired": True, "error": err2,
                    "initial_output": text, "initial_error": err,
                }
                return res
            res["verify"] = {
                "mode": "code", "ok": ok, "repaired": False, "error": err,
                "initial_output": text, "initial_error": err,
            }
        else:
            res["verify"] = {"mode": "code", "ok": True, "repaired": False, "error": None}
    else:
        res["verify"] = {"mode": "none", "ok": True}
    return res


def _accumulate_usage(acc: dict[str, int], cur: dict[str, Any] | None) -> dict[str, int]:
    if not isinstance(cur, dict):
        return acc
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = cur.get(k)
        if isinstance(v, (int, float)):
            acc[k] = acc.get(k, 0) + int(v)
    return acc


def run_tool_loop(url: str, payload: dict[str, Any], *, api_key: str | None = None,
                  timeout: float = 60.0, tools_profile: str = "smart",
                  allow_exec: bool = False, allow_net: bool = False,
                  max_steps: int = 8, workspace: str | Path | None = None,
                  cfg: Any = None, system_prompt: str = "") -> dict[str, Any]:
    """Run an agentic tool-calling loop against an OpenAI-compatible /v1/chat/completions server."""
    from . import tools as raptor_tools

    eff_profile = (tools_profile or "").strip().lower()
    eff_allow_net = bool(allow_net) or (eff_profile in ("smart", "web", "all"))
    schema = raptor_tools.tools_schema(tools_profile, cfg=cfg)
    ctx = raptor_tools.ToolContext(
        workspace=Path(workspace) if workspace else Path.cwd(),
        allow_exec=allow_exec,
        allow_net=eff_allow_net,
    )
    messages: list[dict[str, Any]] = list(payload.get("messages") or [])
    tool_guide = ""
    if schema:
        tool_names = ", ".join(t["function"]["name"] for t in schema)
        tool_guide = (
            f"You have access to tools: {tool_names}. "
            "Use tools whenever you need live web information, file contents, or system facts; "
            "call a tool rather than guessing, and base your final answer on the tool results."
        )
    sys_parts = [p.strip() for p in (system_prompt, tool_guide) if p and p.strip()]
    combined_sys = "\n\n".join(sys_parts)
    if combined_sys:
        if messages and messages[0].get("role") == "system":
            existing = str(messages[0].get("content") or "").strip()
            merged = f"{combined_sys}\n\n{existing}".strip() if existing else combined_sys
            messages[0] = {**messages[0], "content": merged}
        else:
            messages.insert(0, {"role": "system", "content": combined_sys})

    base_payload = dict(payload)
    if schema:
        base_payload["tools"] = schema
        base_payload.setdefault("tool_choice", "auto")

    tool_trace: list[dict[str, Any]] = []
    total_usage: dict[str, int] = {}
    last_timings: dict[str, Any] = {}
    last_content = ""
    steps_limit = max(1, int(max_steps))

    for step in range(steps_limit):
        step_payload = dict(base_payload)
        step_payload["messages"] = list(messages)

        resp = post_chat(url, step_payload, api_key=api_key, timeout=timeout)
        _accumulate_usage(total_usage, resp.get("usage"))
        if resp.get("timings"):
            last_timings = resp["timings"]
        last_content = resp.get("content") or ""

        choice_msg = ((resp.get("response") or {}).get("choices") or [{}])[0].get("message")
        msg_obj: dict[str, Any] = dict(choice_msg) if isinstance(choice_msg, dict) else {"content": last_content}
        if not msg_obj.get("content") and last_content:
            msg_obj["content"] = last_content

        calls = raptor_tools.extract_tool_calls(msg_obj)

        # Retry malformed tool JSON up to 2x at temperature=0.0
        malformed_retries = 0
        while calls and any(c.get("parse_error") for c in calls) and malformed_retries < 2:
            malformed_retries += 1
            errs = "; ".join(f"{c.get('name') or '?'}: {c.get('parse_error')}" for c in calls if c.get("parse_error"))
            retry_msgs = list(messages) + [
                {"role": "assistant", "content": msg_obj.get("content") or ""},
                {"role": "user", "content": f"Your tool call JSON was malformed ({errs}). Re-emit the tool call as valid JSON only."},
            ]
            retry_payload = dict(base_payload)
            retry_payload["messages"] = retry_msgs
            retry_payload["temperature"] = 0.0
            resp = post_chat(url, retry_payload, api_key=api_key, timeout=timeout)
            _accumulate_usage(total_usage, resp.get("usage"))
            if resp.get("timings"):
                last_timings = resp["timings"]
            last_content = resp.get("content") or ""
            choice_msg = ((resp.get("response") or {}).get("choices") or [{}])[0].get("message")
            msg_obj = dict(choice_msg) if isinstance(choice_msg, dict) else {"content": last_content}
            if not msg_obj.get("content") and last_content:
                msg_obj["content"] = last_content
            calls = raptor_tools.extract_tool_calls(msg_obj)

        if not calls:
            return {
                "ok": True,
                "content": last_content,
                "tool_trace": tool_trace,
                "usage": total_usage,
                "timings": last_timings,
                "steps": step + 1,
            }

        if any(c.get("parse_error") for c in calls):
            return {
                "ok": False,
                "error": "malformed tool call JSON after retries",
                "content": last_content,
                "tool_trace": tool_trace,
                "usage": total_usage,
                "timings": last_timings,
                "steps": step + 1,
            }

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg_obj.get("content") or ""}
        if msg_obj.get("tool_calls"):
            assistant_msg["tool_calls"] = msg_obj["tool_calls"]
        messages.append(assistant_msg)

        for tc in calls:
            result = raptor_tools.run_tool(tc["name"], tc["arguments"], ctx=ctx, cfg=cfg)
            tool_trace.append({
                "step": step + 1,
                "id": tc["id"],
                "name": tc["name"],
                "arguments": tc["arguments"],
                "result": result,
            })
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": tc["name"],
                "content": json.dumps(result, ensure_ascii=False),
            })

    return {
        "ok": True,
        "content": last_content,
        "tool_trace": tool_trace,
        "usage": total_usage,
        "timings": last_timings,
        "steps": steps_limit,
        "max_steps_reached": True,
    }

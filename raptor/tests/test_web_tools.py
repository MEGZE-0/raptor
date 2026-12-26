"""Unit tests for web_search, smart tool profile, and run_tool_loop web execution."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from raptor import run as runner, tools


class _FakeResponse:
    def __init__(self, body: str, url: str = "https://html.duckduckgo.com/html/"):
        self._raw = body.encode("utf-8")
        self._url = url
        self.status = 200

    def read(self, n: int = -1) -> bytes:
        return self._raw if n < 0 else self._raw[:n]

    def geturl(self) -> str:
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_web_search_html_parsing_and_uddg_unwrap(monkeypatch):
    sample_html = """
    <html><body>
      <div class="result results_links">
        <h2 class="result__title">
          <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpy&amp;rut=123">
            <b>Python</b> Docs
          </a>
        </h2>
        <a class="result__snippet">Official <b>Python</b> documentation and tutorials.</a>
      </div>
      <div class="result results_links">
        <h2 class="result__title">
          <a rel="nofollow" class="result__a" href="https://peps.python.org/">PEP Index</a>
        </h2>
        <div class="result__snippet">Python Enhancement Proposals.</div>
      </div>
      <div class="result results_links">
        <h2 class="result__title">
          <a rel="nofollow" class="result__a" href="https://pypi.org/">PyPI</a>
        </h2>
        <div class="result__snippet">Python Package Index.</div>
      </div>
    </body></html>
    """
    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=15.0):
        seen_urls.append(req.full_url)
        assert "Mozilla/5.0" in req.get_header("User-agent")
        return _FakeResponse(sample_html, req.full_url)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    res = tools.web_search("python docs", max_results=2)
    assert res["ok"] is True
    assert res["query"] == "python docs"
    assert len(res["results"]) == 2
    assert res["results"][0] == {
        "title": "Python Docs",
        "url": "https://example.com/py",
        "snippet": "Official Python documentation and tutorials.",
    }
    assert res["results"][1] == {
        "title": "PEP Index",
        "url": "https://peps.python.org/",
        "snippet": "Python Enhancement Proposals.",
    }
    assert len(seen_urls) == 1
    assert "html.duckduckgo.com/html/?q=python+docs" in seen_urls[0]


def test_web_search_json_fallback_when_html_empty(monkeypatch):
    seen_urls: list[str] = []

    def fake_urlopen(req, timeout=15.0):
        seen_urls.append(req.full_url)
        if "html.duckduckgo.com" in req.full_url:
            return _FakeResponse("<html><body><div>No results</div></body></html>", req.full_url)
        payload = {
            "Heading": "Python (programming language)",
            "AbstractText": "Python is a high-level programming language.",
            "AbstractURL": "https://en.wikipedia.org/wiki/Python_(programming_language)",
            "RelatedTopics": [
                {
                    "FirstURL": "https://duckduckgo.com/CPython",
                    "Text": "CPython - The reference implementation of Python.",
                }
            ],
        }
        return _FakeResponse(json.dumps(payload), req.full_url)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    res = tools.web_search("python", max_results=5)
    assert res["ok"] is True
    assert len(res["results"]) == 2
    assert res["results"][0]["title"] == "Python (programming language)"
    assert res["results"][0]["url"] == "https://en.wikipedia.org/wiki/Python_(programming_language)"
    assert "high-level programming language" in res["results"][0]["snippet"]
    assert res["results"][1]["url"] == "https://duckduckgo.com/CPython"
    assert len(seen_urls) == 2
    assert "api.duckduckgo.com" in seen_urls[1]
    assert "format=json" in seen_urls[1]
    assert "no_html=1" in seen_urls[1]


def test_web_search_gate_and_error_handling(tmp_path: Path, monkeypatch):
    ctx_no_net = tools.ToolContext(workspace=tmp_path, allow_net=False)
    blocked = tools.run_tool("web_search", {"query": "raptor"}, ctx=ctx_no_net)
    assert blocked["ok"] is False
    assert "allow_net=False" in blocked["error"]

    def failing_urlopen(req, timeout=15.0):
        raise OSError("network unreachable")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    ctx_net = tools.ToolContext(workspace=tmp_path, allow_net=True)
    failed = tools.run_tool("web_search", {"query": "raptor"}, ctx=ctx_net)
    assert failed["ok"] is False
    assert "network unreachable" in failed["error"]


def test_smart_web_all_profiles_include_web_search():
    smart_names = {s.name for s in tools.list_tools("smart")}
    assert smart_names == {
        "read_file",
        "list_dir",
        "search_files",
        "system_info",
        "web_search",
        "web_fetch",
    }
    web_names = {s.name for s in tools.list_tools("web")}
    assert "web_search" in web_names
    assert "web_fetch" in web_names
    all_names = {s.name for s in tools.list_tools("all")}
    assert "web_search" in all_names
    assert tools.BUILTIN_TOOLS["web_search"].risk == "net"


def test_run_tool_loop_smart_default_executes_web_search_native_and_tagged(tmp_path: Path, monkeypatch):
    html = (
        '<div class="result"><a class="result__a" href="https://example.com/news">'
        'Latest News</a><a class="result__snippet">Fresh update today.</a></div>'
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=15.0: _FakeResponse(html, req.full_url),
    )

    seen_payloads: list[dict] = []
    responses = iter([
        # Step 1: fallback <tool_call> format
        {
            "ok": True,
            "content": '<tool_call>{"name": "web_search", "arguments": {"query": "latest news", "max_results": 3}}</tool_call>',
            "usage": {"prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25},
            "response": {"choices": [{"message": {"content": '<tool_call>{"name": "web_search", "arguments": {"query": "latest news", "max_results": 3}}</tool_call>'}}]},
        },
        # Step 2: native OpenAI tool_calls format
        {
            "ok": True,
            "content": "",
            "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
            "response": {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_native_1",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query": "more news"}',
                            },
                        }],
                    }
                }]
            },
        },
        # Step 3: final answer
        {
            "ok": True,
            "content": "Here is the summary: Fresh update today.",
            "usage": {"prompt_tokens": 45, "completion_tokens": 9, "total_tokens": 54},
            "response": {"choices": [{"message": {"content": "Here is the summary: Fresh update today."}}]},
        },
    ])

    def fake_post_chat(url, payload, api_key=None, timeout=60.0):
        seen_payloads.append(payload)
        return next(responses)

    monkeypatch.setattr(runner, "post_chat", fake_post_chat)

    res = runner.run_tool_loop(
        "http://127.0.0.1:8080",
        {"model": "local", "messages": [{"role": "user", "content": "Search the web for latest news"}]},
        workspace=tmp_path,
        system_prompt="Be concise and cite sources.",
    )
    assert res["ok"] is True
    assert res["content"] == "Here is the summary: Fresh update today."
    assert len(res["tool_trace"]) == 2
    assert res["tool_trace"][0]["name"] == "web_search"
    assert res["tool_trace"][0]["result"]["ok"] is True
    assert res["tool_trace"][0]["result"]["results"][0]["url"] == "https://example.com/news"
    assert res["tool_trace"][1]["id"] == "call_native_1"
    assert res["tool_trace"][1]["result"]["ok"] is True

    # Verify default smart profile tools & injected system prompt
    first_msgs = seen_payloads[0]["messages"]
    assert first_msgs[0]["role"] == "system"
    assert "Be concise and cite sources." in first_msgs[0]["content"]
    assert "web_search" in first_msgs[0]["content"]
    tool_names = {t["function"]["name"] for t in seen_payloads[0]["tools"]}
    assert {"web_search", "web_fetch", "read_file"} <= tool_names
